import torch

checkpoint = torch.load('./hossein_output32_32/checkpoint-best.pth', map_location='cpu')
print("Checkpoint keys:", checkpoint.keys())

if 'model' in checkpoint:
    model_state = checkpoint['model']
    print("\nModel state keys (first 20):")
    for i, (k, v) in enumerate(list(model_state.items())[:20]):
        print(f"  {k}: {v.shape}")
    
    print("\nLooking for downsample layer keys:")
    for k in model_state.keys():
        if 'downsample' in k:
            print(f"  {k}")