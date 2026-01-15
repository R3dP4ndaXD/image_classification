"""Trainer class for model training and evaluation."""

import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from sklearn.metrics import f1_score
from .utils import count_parameters


class Trainer:
    """Handles training, evaluation, and checkpoint saving.
    
    Args:
        model: PyTorch model
        device: torch.device
        checkpoint_dir: Directory to save checkpoints
    """
    def __init__(self, model, device, checkpoint_dir='checkpoints'):
        self.model = model.to(device)
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.criterion = nn.CrossEntropyLoss()
        self.history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [],
            'lr': []
        }
        self.best_val_acc = 0
        self.config = None
    
    def _create_optimizer(self, config):
        """Create optimizer based on config."""
        if config.get('optimizer', 'adam') == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=config['lr'],
                weight_decay=config.get('weight_decay', 1e-4)
            )
        else:
            return optim.SGD(
                self.model.parameters(),
                lr=config['lr'],
                momentum=config.get('momentum', 0.9),
                weight_decay=config.get('weight_decay', 1e-4)
            )
    
    def _create_scheduler(self, optimizer, config):
        """Create learning rate scheduler based on config."""
        scheduler_type = config.get('scheduler', 'cosine')
        
        if scheduler_type == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config['epochs'],
                eta_min=config.get('min_lr', 1e-6)
            )
        elif scheduler_type == 'cosine_warmup':
            # Cosine with warm restarts
            return optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=config.get('T_0', 10),
                T_mult=config.get('T_mult', 2),
                eta_min=config.get('min_lr', 1e-6)
            )
        elif scheduler_type == 'multistep':
            return optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=config.get('milestones', [30, 40]),
                gamma=config.get('lr_factor', 0.1)
            )
        elif scheduler_type == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode='max',
                factor=config.get('lr_factor', 0.1),
                patience=config.get('patience', 5),
                verbose=True
            )
        else:
            return None
    
    def train_epoch(self, train_loader, optimizer):
        """Train for one epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        for images, labels in train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        
        acc = 100. * correct / total
        f1 = f1_score(all_labels, all_preds, average='weighted')
        return running_loss / len(train_loader), acc, f1
    
    def evaluate(self, test_loader):
        """Evaluate model on test/validation set."""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        acc = 100. * correct / total
        f1 = f1_score(all_labels, all_preds, average='weighted')
        return running_loss / len(test_loader), acc, f1, all_preds, all_labels
    
    def train(self, train_loader, val_loader, config):
        """Full training loop.
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            config: Training configuration dict with keys:
                - name: Experiment name (used for saving)
                - epochs: Number of epochs
                - lr: Learning rate
                - optimizer: 'adam' or 'sgd'
                - scheduler: 'cosine', 'cosine_warmup', 'multistep', 'plateau'
                - weight_decay: L2 regularization
                
        Returns:
            history: Training history dict
            best_val_acc: Best validation accuracy achieved
        """
        self.config = config
        self.history = {
            'train_loss': [], 'train_acc': [], 'train_f1': [],
            'val_loss': [], 'val_acc': [], 'val_f1': [],
            'lr': []
        }
        self.best_val_acc = 0
        
        optimizer = self._create_optimizer(config)
        scheduler = self._create_scheduler(optimizer, config)
        
        print("=" * 70)
        print(f"Training: {config['name']}")
        print(f"Model parameters: {count_parameters(self.model):,}")
        print(f"Config: {config}")
        print("=" * 70)
        
        for epoch in range(config['epochs']):
            start_time = time.time()
            
            # Train
            train_loss, train_acc, train_f1 = self.train_epoch(train_loader, optimizer)
            
            # Evaluate on validation set
            val_loss, val_acc, val_f1, _, _ = self.evaluate(val_loader)
            
            # Step scheduler
            if scheduler is not None:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_acc)
                else:
                    scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['train_f1'].append(train_f1)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_f1'].append(val_f1)
            self.history['lr'].append(optimizer.param_groups[0]['lr'])
            
            # Save best model based on validation accuracy
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self._save_checkpoint(config['name'], is_best=True)
            
            elapsed = time.time() - start_time
            
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1}/{config['epochs']} ({elapsed:.1f}s) | "
                      f"Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%, F1={train_f1:.4f} | "
                      f"Val: Loss={val_loss:.4f}, Acc={val_acc:.2f}%, F1={val_f1:.4f} | "
                      f"LR={optimizer.param_groups[0]['lr']:.6f}")
        
        # Add best_val_acc to history (scalar, not array)
        self.history['best_val_acc'] = self.best_val_acc
        
        # Save final checkpoint with history
        self._save_checkpoint(config['name'], is_best=False, save_history=True)
        
        print(f"\nBest Validation Accuracy: {self.best_val_acc:.2f}%")
        return self.history, self.best_val_acc
    
    def save_test_metrics(self, test_acc: float, test_f1: float, name: str):
        """Save test metrics to history file after final evaluation."""
        history_path = self.checkpoint_dir / f"{name}_history.json"
        if history_path.exists():
            with open(history_path, 'r') as f:
                history = json.load(f)
            history['test_acc'] = test_acc
            history['test_f1'] = test_f1
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=2)
            print(f"Saved test metrics to {history_path}")
    
    def _save_checkpoint(self, name, is_best=False, save_history=False):
        """Save model checkpoint and optionally history."""
        suffix = '_best' if is_best else '_final'
        
        # Save model weights
        model_path = self.checkpoint_dir / f"{name}{suffix}.pth"
        torch.save(self.model.state_dict(), model_path)
        
        if save_history:
            # Save training history
            history_path = self.checkpoint_dir / f"{name}_history.json"
            with open(history_path, 'w') as f:
                json.dump(self.history, f, indent=2)
            
            # Save config
            config_path = self.checkpoint_dir / f"{name}_config.json"
            with open(config_path, 'w') as f:
                # Convert non-serializable items
                config_save = {k: str(v) if not isinstance(v, (int, float, str, list, dict, bool, type(None))) else v 
                              for k, v in self.config.items()}
                config_save['model_params'] = count_parameters(self.model)
                json.dump(config_save, f, indent=2)
            
            print(f"Saved: {model_path}, {history_path}, {config_path}")
    
    def load_checkpoint(self, path):
        """Load model weights from checkpoint."""
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        print(f"Loaded checkpoint from {path}")
