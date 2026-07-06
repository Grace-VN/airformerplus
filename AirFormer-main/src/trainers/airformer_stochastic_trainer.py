import time
import numpy as np
import torch
from torch import device, nn
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim import Adam
from src.base.trainer import BaseTrainer
from src.utils import graph_algo


class Trainer(BaseTrainer):
    def __init__(self, **args):
        super(Trainer, self).__init__(**args)
        self._optimizer = Adam(self.model.parameters(), self._base_lr)
        self._supports = self._calculate_supports(
            args['adj_mat'], args['filter_type'])
        self._lr_scheduler = MultiStepLR(self._optimizer,
                                         self._steps,
                                         gamma=self._lr_decay_ratio)
        self.rec_mae = nn.L1Loss()
        self.alpha = 1

    def _calculate_supports(self, adj_mat, filter_type):
        # For GNNs, not for AirFormer
        num_nodes = adj_mat.shape[0]
        new_adj = adj_mat + np.eye(num_nodes)

        if filter_type == "scalap":
            supports = [graph_algo.calculate_scaled_laplacian(
                new_adj).todense()]
        elif filter_type == "normlap":
            supports = [graph_algo.calculate_normalized_laplacian(
                new_adj).astype(np.float32).todense()]
        elif filter_type == "symnadj":
            supports = [graph_algo.sym_adj(new_adj)]
        elif filter_type == "transition":
            supports = [graph_algo.asym_adj(new_adj)]
        elif filter_type == "doubletransition":
            supports = [graph_algo.asym_adj(new_adj),
                        graph_algo.asym_adj(np.transpose(new_adj))]
        elif filter_type == "identity":
            supports = [np.diag(np.ones(new_adj.shape[0])).astype(np.float32)]
        else:
            error = 0
            assert error, "adj type not defined"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        supports = [torch.tensor(i).to(device) for i in supports]
        return supports

    pred, X_rec, kl_output = self.model(X, supports)
    pred, label = self._inverse_transform([pred, label])

    pred_loss = self.loss_fn(pred, label, 0.0)
    rec_loss = self.rec_mae(X_rec[..., :6], X[..., :6])

    # Handle both scalar and dict KL loss
    if isinstance(kl_output, dict):
        # Hierarchical: kl_output is dict with per-level breakdown
        kl_loss = sum(v for k, v in kl_output.items() 
                    if 'kl_weighted' in k or 'decorr' in k)
        kl_loss_scalar = kl_loss
    else:
        # Original: kl_output is scalar
        kl_loss = kl_output
        kl_loss_scalar = kl_loss.item() if isinstance(kl_loss, torch.Tensor) else kl_loss

    loss = pred_loss + self.alpha * (rec_loss + kl_loss_scalar)

    return loss.item(), pred_loss.item(), rec_loss.item(), \
        (kl_loss_scalar.item() if isinstance(kl_loss_scalar, torch.Tensor) 
            else kl_loss_scalar)

    def train(self):
        '''
        rewrite the train process due to the stochastic stage
        '''
        self.logger.info("start training !!!!!")

        # training phase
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
                loss, pred_loss, rec_loss, kl_loss = self.train_batch(
                    X, label, iter)
                train_losses.append(loss)
                pred_losses.append(pred_loss)
                rec_losses.append(rec_loss)
                kl_losses.append(kl_loss)
                iter += 1
                if iter != None:
                    if iter % self._save_iter == 0:
                        val_loss = self.evaluate()
                    is_hierarchical = getattr(self.model, 'use_hierarchical_latent', False)
                    if is_hierarchical:
                        message = f'Epoch [{epoch}/{self._max_epochs}] ({iter}) \
                                train: {np.mean(train_losses):.4f}, \
                                pred: {np.mean(pred_losses):.4f}, \
                                rec: {np.mean(rec_losses):.4f}, \
                                kl: {np.mean(kl_losses):.4f}, \
                                val: {val_loss:.4f} [Hierarchical VAE]'
                    else:
                        message = f'Epoch [{epoch}/{self._max_epochs}] ({iter}) \
                                train: {np.mean(train_losses):.4f}, \
                                pred: {np.mean(pred_losses):.4f}, \
                                rec: {np.mean(rec_losses):.4f}, \
                                kl: {np.mean(kl_losses):.4f}, \
                                val: {val_loss:.4f}'
                        self.logger.info(message)

                        if val_loss < np.min(val_losses):
                            model_file_name = self.save_model(
                                epoch, self._save_path, self._n_exp)
                            self._logger.info(
                                'Val loss decrease from {:.4f} to {:.4f}, '
                                'saving to {}'.format(np.min(val_losses), val_loss, model_file_name))
                            val_losses.append(val_loss)
                            saved_epoch = epoch

            end_time = time.time()
            self.logger.info("epoch complete")
            self.logger.info("evaluating now!")

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            val_loss = self.evaluate()

            if self.lr_scheduler is None:
                new_lr = self._base_lr
            else:
                new_lr = self.lr_scheduler.get_lr()[0]

            message = 'Epoch [{}/{}] ({}) train_mae: {:.4f}, val_mae: {:.4f}, lr: {:.6f}, ' \
                '{:.1f}s'.format(epoch,
                                 self._max_epochs,
                                 iter,
                                 np.mean(train_losses),
                                 val_loss,
                                 new_lr,
                                 (end_time - start_time))
            self._logger.info(message)

            if val_loss < np.min(val_losses):
                model_file_name = self.save_model(
                    epoch, self._save_path, self._n_exp)
                self._logger.info(
                    'Val loss decrease from {:.4f} to {:.4f}, '
                    'saving to {}'.format(np.min(val_losses), val_loss, model_file_name))
                val_losses.append(val_loss)
                saved_epoch = epoch

    def test_batch(self, X, label):
        pred, _, _ = self.model(X, self.supports)
        pred, label = self._inverse_transform([pred, label])
        return pred, label
