import argparse
import yaml
from src.utils.args import get_public_config, str_to_bool
from src.models.airformerplusplus import AirFormerPlusPlus
from src.trainers.airformerplusplus_trainer import AirFormerPlusPlusTrainer
from src.utils.helper import get_dataloader, check_device, get_num_nodes
from src.utils.graph_algo import load_graph_data
import torch
import os
import numpy as np


def get_config():
    parser = get_public_config()
    
    # AirFormer++ specific
    parser.add_argument('--model_name', type=str, default='airformer_plusplus',
                       help='model name')
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--filter_type', type=str, default='doubletransition')
    parser.add_argument('--n_hidden', type=int, default=32)
    parser.add_argument('--num_heads', type=int, default=2)
    parser.add_argument('--dartboard', type=int, default=0)

    parser.add_argument('--base_lr', type=float, default=5e-4)
    parser.add_argument('--lr_decay_ratio', type=float, default=0.5)
    
    args = parser.parse_args()
    args.steps = [12000]
    
    print(f"Configuration: {vars(args)}")
    
    # Setup paths
    folder_name = (f'{args.n_hidden}-{args.num_heads}-{args.dropout}-'
                   f'{args.stochastic_flag}-{args.spatial_flag}-'
                   f'{args.use_hierarchical_latent}-{args.use_adaptive_spatial}')
    
    args.log_dir = f'./logs/{args.dataset}/{args.model_name}/{folder_name}/'
    args.num_nodes = get_num_nodes(args.dataset)
    args.support_len = 2
    args.datapath = os.path.join('./data', args.dataset)
    args.graph_pkl = f'data/sensor_graph/adj_mx_{args.dataset.lower()}.pkl'
    
    if args.seed != 0:
        torch.manual_seed(args.seed)
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    
    return args


def main():
    args = get_config()
    device = check_device()
    _, _, adj_mat = load_graph_data(args.graph_pkl)
    
    # Create model
    model = AirFormerPlusPlus(
        dropout=args.dropout,
        spatial_flag=args.spatial_flag,
        stochastic_flag=args.stochastic_flag,
        hidden_channels=args.n_hidden,
        end_channels=args.n_hidden * 8,
        num_heads=args.num_heads,
        dartboard=args.dartboard,
        name=args.model_name,
        dataset=args.dataset,
        device=device,
        num_nodes=args.num_nodes,
        seq_len=args.seq_len,
        horizon=args.horizon,
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        
        # NEW: Hierarchical parameters
        use_hierarchical_latent=args.use_hierarchical_latent,
        base_latent_dim=args.base_latent_dim,
        latent_growth_factor=args.latent_growth_factor,
        
        # NEW: Adaptive parameters
        num_sectors=args.num_sectors,
        use_adaptive_spatial=args.use_adaptive_spatial,
        use_adaptive_temporal=args.use_adaptive_temporal,
    )
    
    data = get_dataloader(args.datapath, args.batch_size, args.output_dim)
    
    # Create trainer
    trainer = AirFormerPlusPlusTrainer(
        model=model,
        adj_mat=adj_mat,
        filter_type=args.filter_type,
        data=data,
        aug=args.aug,
        base_lr=args.base_lr,
        steps=[3, 6, 9],
        lr_decay_ratio=args.lr_decay_ratio,
        log_dir=args.log_dir,
        n_exp=args.n_exp,
        save_iter=args.save_iter,
        clip_grad_value=args.max_grad_norm,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device=device
    )
    
    if args.mode == 'train':
        trainer.train()
        trainer.test(-1, 'test')
    else:
        trainer.test(-1, args.mode)


if __name__ == "__main__":
    main()