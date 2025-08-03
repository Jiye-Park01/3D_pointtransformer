import torch
import torch.nn as nn
from model.pointtransformer.pointtransformer_seg import pointtransformer_seg_repro_with_decoder

def test_decoder():
    """
    Test the Point Transformer with FoldingNet decoder
    """
    # Model parameters
    batch_size = 2
    num_points = 1024
    input_features = 6  # xyz + rgb
    
    # Create model
    model = pointtransformer_seg_repro_with_decoder(
        c=input_features,
        num_points=2048,  # Number of points to reconstruct
        use_decoder=True
    )
    model = model.cuda()
    
    # Create dummy input
    # Simulate point cloud data: [N, 3] coordinates + [N, 3] features
    total_points = batch_size * num_points
    coords = torch.randn(total_points, 3).cuda()  # [N, 3] - point coordinates
    features = torch.randn(total_points, 3).cuda()  # [N, 3] - point features (e.g., RGB)
    
    # Combine coordinates and features
    input_data = torch.cat([coords, features], dim=1)  # [N, 6]
    
    # Create offset tensor to indicate batch boundaries
    # For simplicity, assume equal number of points per batch
    offsets = torch.tensor([num_points, 2 * num_points]).cuda()  # [batch_size]
    
    # Forward pass
    with torch.no_grad():
        output = model([coords, input_data, offsets])
    
    # Print output shapes
    print("Model output:")
    for key, value in output.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
        else:
            print(f"  {key}: {type(value)}")
    
    # Test reconstruction quality (simplified)
    reconstructed_points = output['reconstructed_points']  # [B, num_points, 3]
    print(f"\nReconstructed points shape: {reconstructed_points.shape}")
    print(f"Reconstructed points range: [{reconstructed_points.min():.3f}, {reconstructed_points.max():.3f}]")
    
    # Test without decoder
    model_no_decoder = pointtransformer_seg_repro_with_decoder(
        c=input_features,
        use_decoder=False
    ).cuda()
    
    with torch.no_grad():
        encoder_features = model_no_decoder([coords, input_data, offsets])
    
    print(f"\nEncoder features shape (no decoder): {encoder_features.shape}")

if __name__ == "__main__":
    test_decoder() 