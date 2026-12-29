"""
Deep Learning Tabular Classifier for astronomical observations using PyTorch.
Implements a multi-layer perceptron (AstroMLP) with Batch Normalization,
Dropout regularization, Class-Weighted Cross-Entropy Loss, and Early Stopping.
"""

import os
import logging
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class AstroMLP(nn.Module):
    """
    Multilayer Tabular Neural Network with Residual Connections and Batch Normalization.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int = 3,
        hidden_dims: List[int] = [128, 64, 32],
        dropout_rate: float = 0.25
    ):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.SiLU(),  # Smooth, non-monotonic activation
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature_extractor(x)
        logits = self.classifier(feat)
        return logits


class AstronomicalNeuralNet:
    """
    PyTorch-based Deep Learning Classifier wrapper for tabular astronomical data.
    """

    def __init__(
        self,
        hidden_dims: List[int] = [128, 64, 32],
        dropout_rate: float = 0.25,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 40,
        patience: int = 7,
        device: Optional[str] = None
    ):
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.scaler = StandardScaler()
        self.model: Optional[AstroMLP] = None
        self.classes_: Optional[np.ndarray] = None
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}
        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": []
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> "AstronomicalNeuralNet":
        self.classes_ = np.sort(np.unique(y_train))
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes_)}
        self.idx_to_class = {idx: cls for idx, cls in enumerate(self.classes_)}

        # Standardize features
        X_train_scaled = self.scaler.fit_transform(X_train)
        y_train_idx = np.array([self.class_to_idx[y] for y in y_train])

        # Compute balanced class weights for Cross-Entropy Loss
        class_counts = np.bincount(y_train_idx)
        total_samples = len(y_train_idx)
        weights = total_samples / (len(self.classes_) * class_counts.astype(np.float32))
        class_weights_tensor = torch.tensor(weights, dtype=torch.float32).to(self.device)

        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

        train_dataset = TensorDataset(
            torch.tensor(X_train_scaled, dtype=torch.float32),
            torch.tensor(y_train_idx, dtype=torch.long)
        )
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            y_val_idx = np.array([self.class_to_idx[y] for y in y_val])
            val_dataset = TensorDataset(
                torch.tensor(X_val_scaled, dtype=torch.float32),
                torch.tensor(y_val_idx, dtype=torch.long)
            )
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        else:
            val_loader = None

        input_dim = X_train.shape[1]
        self.model = AstroMLP(
            input_dim=input_dim,
            num_classes=len(self.classes_),
            hidden_dims=self.hidden_dims,
            dropout_rate=self.dropout_rate
        ).to(self.device)

        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5
        )

        logger.info(f"Training AstroMLP on {self.device} across {self.epochs} max epochs...")
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            total_train_loss = 0.0
            correct_train = 0
            n_train = 0

            for bx, by in train_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                optimizer.zero_grad()
                out = self.model(bx)
                loss = criterion(out, by)
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item() * len(by)
                preds = out.argmax(dim=1)
                correct_train += (preds == by).sum().item()
                n_train += len(by)

            train_loss = total_train_loss / n_train
            train_acc = correct_train / n_train
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)

            val_loss, val_acc = 0.0, 0.0
            if val_loader is not None:
                self.model.eval()
                total_val_loss = 0.0
                correct_val = 0
                n_val = 0
                with torch.no_grad():
                    for bx, by in val_loader:
                        bx, by = bx.to(self.device), by.to(self.device)
                        out = self.model(bx)
                        loss = criterion(out, by)
                        total_val_loss += loss.item() * len(by)
                        preds = out.argmax(dim=1)
                        correct_val += (preds == by).sum().item()
                        n_val += len(by)

                val_loss = total_val_loss / n_val
                val_acc = correct_val / n_val
                self.history["val_loss"].append(val_loss)
                self.history["val_acc"].append(val_acc)
                scheduler.step(val_loss)

                # Early stopping check
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        logger.info(f"Early stopping triggered at epoch {epoch}.")
                        break

            if epoch % 5 == 0 or epoch == 1:
                logger.info(f"Epoch {epoch:02d}/{self.epochs:02d} - Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info(f"Restored best AstroMLP weights (Best Val Loss: {best_val_loss:.4f}).")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        tensor_x = torch.tensor(X_scaled, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor_x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        pred_idx = np.argmax(probs, axis=1)
        return np.array([self.idx_to_class[idx] for idx in pred_idx])

    def save(self, filepath: str):
        checkpoint = {
            "model_state": self.model.state_dict(),
            "scaler": self.scaler,
            "classes": self.classes_,
            "class_to_idx": self.class_to_idx,
            "idx_to_class": self.idx_to_class,
            "hidden_dims": self.hidden_dims,
            "dropout_rate": self.dropout_rate,
            "history": self.history
        }
        torch.save(checkpoint, filepath)
        logger.info(f"Saved PyTorch neural network to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "AstronomicalNeuralNet":
        checkpoint = torch.load(filepath, map_location="cpu", weights_only=False)
        instance = cls(
            hidden_dims=checkpoint["hidden_dims"],
            dropout_rate=checkpoint["dropout_rate"]
        )
        instance.scaler = checkpoint["scaler"]
        instance.classes_ = checkpoint["classes"]
        instance.class_to_idx = checkpoint["class_to_idx"]
        instance.idx_to_class = checkpoint["idx_to_class"]
        instance.history = checkpoint["history"]

        input_dim = instance.scaler.mean_.shape[0]
        instance.model = AstroMLP(
            input_dim=input_dim,
            num_classes=len(instance.classes_),
            hidden_dims=instance.hidden_dims,
            dropout_rate=instance.dropout_rate
        )
        instance.model.load_state_dict(checkpoint["model_state"])
        instance.model.eval()
        return instance
