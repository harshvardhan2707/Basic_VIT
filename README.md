# Basic ViT

A small Vision Transformer image classifier in PyTorch. The patches, class token and position embeddings are written by hand. The encoder layers are PyTorch's `nn.TransformerEncoder`.

## Train

`Dataloader.py` shows the folder layout it expects. MNIST and CIFAR-10 are supported.

```bash
python train.py --project_name mnist --data_path path/to/mnist --dataset_name mnist \
  --optimizer adamw --learning_rate 3e-4 --epochs 20 --image_shape 28 28 --patch_shape 7 7 --channels 1
```

Needs a Weights & Biases login.

## Fixes, December 2026

- Uses learned position embeddings, as in the ViT paper. Before, RoPE was applied to the embeddings.
- The logged loss is now the average per batch.

Models trained before these fixes should be trained again.
