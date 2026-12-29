"""
Data acquisition module for Automated Stellar Classification.
Handles loading, downloading, and querying SDSS DR17 and Gaia DR3 astronomical surveys.
"""

import os
import json
import logging
import urllib.request
import urllib.parse
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SDSS_SKYSERVER_URL = "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch"
GAIA_TAP_URLS = [
    "https://gea.esac.esa.int/tap-server/tap/sync",
    "https://gaia.ari.uni-heidelberg.de/tap/sync",
]


def load_raw_sdss(filepath: str = "data/raw/star_classification.csv") -> pd.DataFrame:
    """
    Load raw SDSS DR17 stellar classification catalog.

    Features:
    - obj_ID: Unique SDSS object identifier
    - alpha, delta: J2000 Right Ascension and Declination [deg]
    - u, g, r, i, z: SDSS broadband magnitudes
    - run_ID, rerun_ID, cam_col, field_ID: SDSS scan parameters
    - spec_obj_ID: Unique spectroscopic object identifier
    - class: Astrophysical class ('GALAXY', 'STAR', 'QSO')
    - redshift: Spectroscopic redshift (z)
    - plate, MJD, fiber_ID: Spectrograph plate, Modified Julian Date, fiber ID
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Raw data file not found at {filepath}")
    logger.info(f"Loading raw SDSS DR17 dataset from {filepath}...")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df):,} observations across {len(df.columns)} columns.")
    return df


def query_sdss_skyserver(sql_query: str, timeout: int = 30) -> pd.DataFrame:
    """
    Execute an ADQL/SQL query directly against SDSS DR17 SkyServer REST API.
    """
    encoded_query = urllib.parse.quote(sql_query)
    url = f"{SDSS_SKYSERVER_URL}?cmd={encoded_query}&format=json"
    req = urllib.request.Request(url, headers={"User-Agent": "AstroML/1.0 (Gaia-SDSS Pipeline)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        if not result or "Rows" not in result[0]:
            return pd.DataFrame()
        return pd.DataFrame(result[0]["Rows"])


def query_gaia_tap(adql_query: str, tap_url: Optional[str] = None, timeout: int = 30) -> pd.DataFrame:
    """
    Execute an ADQL query against Gaia DR3 TAP server.
    """
    urls_to_try = [tap_url] if tap_url else GAIA_TAP_URLS
    for url in urls_to_try:
        try:
            data = urllib.parse.urlencode({
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "QUERY": adql_query
            }).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers={"User-Agent": "AstroML/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                df = pd.read_csv(resp)
                logger.info(f"Successfully retrieved {len(df)} rows from Gaia TAP ({url}).")
                return df
        except Exception as e:
            logger.warning(f"Gaia TAP query failed on {url}: {e}")
    raise ConnectionError("All Gaia DR3 TAP mirrors failed or timed out.")


def get_dataset_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extract comprehensive summary statistics and metadata from the dataset.
    """
    class_counts = df["class"].value_counts().to_dict()
    total = len(df)
    class_dist = {cls: {"count": cnt, "percentage": round(cnt / total * 100, 2)}
                  for cls, cnt in class_counts.items()}
    return {
        "total_records": total,
        "n_features": len(df.columns),
        "class_distribution": class_dist,
        "columns": df.columns.tolist(),
        "missing_values": df.isnull().sum().to_dict(),
    }
