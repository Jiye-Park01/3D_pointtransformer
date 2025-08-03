import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
import logging

from util.autoencoder import AutoencoderDataset
from util.data_util import collate_fn
from util.chamfer_distance import ChamferDistance
from model.pointtransformer.pointtransformer_seg import pointtransformer_seg_repro_with_decoder as Model


def get_logger():
    logger_name = "test-logger"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    fmt = "[%(asctime)s %(levelname)s %(filename)s line %(lineno)d %(process)d] %(message)s"
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)
    return logger


def load_model(checkpoint_path, model, device):
    """Load trained model from checkpoint"""
    if os.path.isfile(checkpoint_path):
        print(f"Loading checkpoint from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            print(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
            print(f"Best loss: {checkpoint.get('best_loss', 'unknown')}")
        else:
            state_dict = checkpoint
            print("Model loaded (no epoch info)")
        
        # Load only matching keys
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict}
        missing_keys = [k for k in model_dict.keys() if k not in state_dict]
        unexpected_keys = [k for k in state_dict.keys() if k not in model_dict]
        
        print(f"Loaded {len(pretrained_dict)} keys from checkpoint")
        if missing_keys:
            print(f"Missing keys: {len(missing_keys)}")
        if unexpected_keys:
            print(f"Unexpected keys: {len(unexpected_keys)}")
        
        # Update model with loaded weights
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        
        model.eval()
        return True
    else:
        print(f"No checkpoint found at: {checkpoint_path}")
        return False


def visualize_point_clouds(original, reconstructed, title, save_path):
    """Visualize original vs reconstructed point clouds"""
    fig = plt.figure(figsize=(15, 5))
    
    # Original point cloud
    ax1 = fig.add_subplot(131, projection='3d')
    ax1.scatter(original[:, 0], original[:, 1], original[:, 2], c='blue', s=1, alpha=0.6)
    ax1.set_title('Original Point Cloud', fontsize=12)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    
    # Reconstructed point cloud
    ax2 = fig.add_subplot(132, projection='3d')
    ax2.scatter(reconstructed[:, 0], reconstructed[:, 1], reconstructed[:, 2], c='red', s=1, alpha=0.6)
    ax2.set_title('Reconstructed Point Cloud', fontsize=12)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    
    # Overlay comparison
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.scatter(original[:, 0], original[:, 1], original[:, 2], c='blue', s=1, alpha=0.4, label='Original')
    ax3.scatter(reconstructed[:, 0], reconstructed[:, 1], reconstructed[:, 2], c='red', s=1, alpha=0.4, label='Reconstructed')
    ax3.set_title('Overlay Comparison', fontsize=12)
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    ax3.legend()
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved to: {save_path}")


def test_model(model, test_loader, criterion, device, save_dir, num_samples=5):
    """Test the trained model on validation data"""
    model.eval()
    total_loss = 0
    total_mse = 0
    num_batches = 0
    
    # Create save directory for visualizations
    vis_dir = os.path.join(save_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    
    sample_count = 0
    
    with torch.no_grad():
        for i, (coord, feat, target, offset) in enumerate(test_loader):
            coord, feat, target, offset = coord.to(device), feat.to(device), target.to(device), offset.to(device)
            
            # Forward pass
            output = model([coord, feat, offset])
            reconstructed_points = output['reconstructed_points']
            
            # Reshape input coordinates to match reconstructed points
            batch_size = offset.shape[0]
            input_points = []
            start_idx = 0
            for end_idx in offset:
                batch_coords = coord[start_idx:end_idx]
                if batch_coords.shape[0] < reconstructed_points.shape[1]:
                    pad_size = reconstructed_points.shape[1] - batch_coords.shape[0]
                    padding = torch.zeros(pad_size, 3, device=batch_coords.device)
                    batch_coords = torch.cat([batch_coords, padding], dim=0)
                else:
                    indices = torch.randperm(batch_coords.shape[0])[:reconstructed_points.shape[1]]
                    batch_coords = batch_coords[indices]
                input_points.append(batch_coords)
                start_idx = end_idx
            
            input_points = torch.stack(input_points, dim=0)
            
            # Calculate loss
            loss = criterion(reconstructed_points, input_points)
            mse = torch.mean((reconstructed_points - input_points) ** 2)
            
            total_loss += loss.item()
            total_mse += mse.item()
            num_batches += 1
            
            # Visualize first few samples
            if sample_count < num_samples:
                for j in range(min(batch_size, num_samples - sample_count)):
                    original = input_points[j].cpu().numpy()
                    reconstructed = reconstructed_points[j].cpu().numpy()
                    
                    # Remove zero padding
                    original = original[original.sum(axis=1) != 0]
                    reconstructed = reconstructed[reconstructed.sum(axis=1) != 0]
                    
                    if len(original) > 0 and len(reconstructed) > 0:
                        vis_path = os.path.join(vis_dir, f'sample_{sample_count + j + 1}.png')
                        visualize_point_clouds(
                            original, 
                            reconstructed, 
                            f'Sample {sample_count + j + 1} (Loss: {loss.item():.4f}, MSE: {mse.item():.4f})',
                            vis_path
                        )
                        sample_count += 1
            
            if sample_count >= num_samples:
                break
    
    avg_loss = total_loss / num_batches
    avg_mse = total_mse / num_batches
    
    return avg_loss, avg_mse


def main():
    parser = argparse.ArgumentParser(description='Test Autoencoder Model')
    parser.add_argument('--checkpoint', type=str, required=True, 
                       help='Path to model checkpoint (model_best.pth or model_last.pth)')
    parser.add_argument('--data_root', type=str, default='data/pointcloud_sampling',
                       help='Path to data directory')
    parser.add_argument('--save_dir', type=str, default='exp/autoencoder/test_results',
                       help='Directory to save test results')
    parser.add_argument('--num_samples', type=int, default=5,
                       help='Number of samples to visualize')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size for testing')
    args = parser.parse_args()
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = get_logger()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load data
    logger.info("Loading test data...")
    test_data = AutoencoderDataset(split='val', data_root=args.data_root, loop=1)
    test_loader = torch.utils.data.DataLoader(
        test_data, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4, 
        collate_fn=collate_fn
    )
    logger.info(f"Test dataset size: {len(test_data)}")
    
    # Create model
    logger.info("Creating model...")
    model = Model(c=3, k=1, num_points=2048, use_decoder=True)
    model = model.to(device)
    
    # Load checkpoint
    if not load_model(args.checkpoint, model, device):
        logger.error("Failed to load model checkpoint!")
        return
    
    # Setup loss function
    criterion = ChamferDistance(reduction='mean')
    
    # Test model
    logger.info("Testing model...")
    avg_loss, avg_mse = test_model(model, test_loader, criterion, device, args.save_dir, args.num_samples)
    
    # Print results
    logger.info("=" * 60)
    logger.info("TEST RESULTS")
    logger.info("=" * 60)
    logger.info(f"Average Loss: {avg_loss:.6f}")
    logger.info(f"Average MSE: {avg_mse:.6f}")
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Results saved to: {args.save_dir}")
    logger.info("=" * 60)
    
    # Save results to file
    results_file = os.path.join(args.save_dir, 'test_results.txt')
    with open(results_file, 'w') as f:
        f.write(f"Average Loss: {avg_loss:.6f}\n")
        f.write(f"Average MSE: {avg_mse:.6f}\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Number of samples visualized: {args.num_samples}\n")
    
    logger.info(f"Results saved to: {results_file}")


if __name__ == '__main__':
    main() 