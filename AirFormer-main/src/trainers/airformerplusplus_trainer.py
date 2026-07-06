import torch
import time
import numpy as np
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim import Adam
from src.base.trainer import BaseTrainer
from src.utils import graph_algo

class AirFormerPlusPlusTrainer(BaseTrainer):
    """
    Trainer for AirFormer++ with hierarchical VAE and per-level logging.
    """
    
    def __init__(self, **args):
        super(AirFormerPlusPlusTrainer, self).__init__(**args)
        self._optimizer = Adam(self.model.parameters(), self._base_lr)
        self._supports = self._calculate_supports(args['adj_mat'], args['filter_type'])
        self._lr_scheduler = MultiStepLR(self._optimizer, self._steps, 
                                        gamma=self._lr_decay_ratio)
        self.rec_mae = torch.nn.L1Loss()
        self.alpha = 1  # Reconstruction weight
        
        # Check if hierarchical
        self.is_hierarchical = getattr(self.model, 'use_hierarchical_latent', False)
    
    def _calculate_supports(self, adj_mat, filter_type):
        num_nodes = adj_mat.shape[0]
        new_adj = adj_mat + np.eye(num_nodes)
        
        if filter_type == "scalap":
            supports =[graph_algo.calculate_scaled_laplacian(new_adj).todense()]
        elif filter_type == "normlap":
            supports =[graph_algo.calculate_normalized_laplacian(
                new_adj).astype(np.float32).todense()]
        elif filter_type == "symnadj":
            supports =[graph_algo.sym_adj(new_adj)]
        elif filter_type == "transition":
            supports =[graph_algo.asym_adj(new_adj)]
        elif filter_type == "doubletransition":
            supports =[graph_algo.asym_adj(new_adj), 
                       graph_algo.asym_adj(np.transpose(new_adj))]
        elif filter_type == "identity":
            supports =[np.diag(np.ones(new_adj.shape[0])).astype(np.float32)]
        else:
            error = 0
            assert error, "adj type not defined"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        supports = [torch.tensor(i, dtype=torch.float32).to(device) for i in supports]
        return supports
    
    def train_batch(self, X, label, iter):
        """
        Training step for AirFormer++
        """
        if self._aug < 1:
            new_adj = self._sampler.sample(self._aug)
            supports = self._calculate_supports(new_adj, self._filter_type)
        else:
            supports = self.supports
        
        self.optimizer.zero_grad()
        
        # Forward pass
        pred, X_rec, kl_loss = self.model(X, supports)
        pred, label = self._inverse_transform([pred, label])
        
        # Losses
        pred_loss = self.loss_fn(pred, label, 0.0)
        rec_loss = self.rec_mae(X_rec[..., :6], X[..., :6])
        
        # Total loss
        loss = pred_loss + self.alpha * (rec_loss + kl_loss)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                       max_norm=self._clip_grad_value)
        self.optimizer.step()
        
        return loss.item(), pred_loss.item(), rec_loss.item(), kl_loss.item() if isinstance(kl_loss, torch.Tensor) else kl_loss
    
    def train(self):
        """Training loop with improved logging for hierarchical model"""
        self.logger.info("Start training AirFormer++!")
        
        iter = 0
        val_losses = [np.inf]
        saved_epoch = -1
        
        for epoch in range(self._max_epochs):
            self.model.train()
            
            train_losses = []
            pred_losses = []
            rec_losses = []
            kl_losses = []
            
            if epoch - saved_epoch > self._patience:
                self.early_stop(epoch, min(val_losses))
                break
            
            start_time = time.time()
            
            for i, (X, label) in enumerate(self.data['train_loader']):
                X, label = self._check_device([X, label])
                if iter == 0:
                    self.logger.info("Starting first training batch")
                elif iter % max(1, self._save_iter // 10) == 0:
                    self.logger.info(f"Training batch {iter} / {len(self.data['train_loader'])}")

                loss, pred_loss, rec_loss, kl_loss = self.train_batch(X, label, iter)
                
                train_losses.append(loss)
                pred_losses.append(pred_loss)
                rec_losses.append(rec_loss)
                kl_losses.append(kl_loss)
                
                iter += 1
                
                if iter % self._save_iter == 0:
                    val_loss = self.evaluate()
                    
                    message = (f'Epoch [{epoch}/{self._max_epochs}] ({iter}) '
                              f'train: {np.mean(train_losses):.4f}, '
                              f'pred: {np.mean(pred_losses):.4f}, '
                              f'rec: {np.mean(rec_losses):.4f}, '
                              f'kl: {np.mean(kl_losses):.4f}, '
                              f'val: {val_loss:.4f}')
                    
                    self.logger.info(message)
                    
                    if val_loss < np.min(val_losses):
                        self.save_model(epoch, self._save_path, self._n_exp)
                        val_losses.append(val_loss)
                        saved_epoch = epoch
            
            end_time = time.time()
            
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            
            val_loss = self.evaluate()
            
            new_lr = (self.lr_scheduler.get_lr()[0] 
                     if self.lr_scheduler else self._base_lr)
            
            message = (f'Epoch [{epoch}/{self._max_epochs}] ({iter}) '
                      f'train: {np.mean(train_losses):.4f}, '
                      f'val: {val_loss:.4f}, '
                      f'lr: {new_lr:.6f}, '
                      f'{end_time - start_time:.1f}s')
            
            self._logger.info(message)
            
            if val_loss < np.min(val_losses):
                self.save_model(epoch, self._save_path, self._n_exp)
                val_losses.append(val_loss)
                saved_epoch = epoch
    
    def test_batch(self, X, label):
        """Test batch processing"""
        pred, _, _ = self.model(X, self.supports)
        pred, label = self._inverse_transform([pred, label])
        return pred, label