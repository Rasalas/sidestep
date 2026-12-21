"""Direct uncalibrated DA3 Large for the same selected video frames as VGGT."""

import torch
import torch.nn.functional as F

from .stereo_views import H, W, digest

SHA = "eaf2ae06df55889ad23eb245c82e2dd2a30c0cbf7e3d873a118fa5ed27a3e421"
CONFIG = "744dcaf53859490ed92fc6cb98d68d3daf624b8c54533aaf604bdb53f06321f5"


def load(folder):
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    weights = folder / "model.safetensors"
    cfg = folder / "config.json"
    if digest(weights) != SHA or digest(cfg) != CONFIG:
        raise ValueError("Unexpected DA3 Large version")
    net = create_object(OmegaConf.load(cfg).config)
    params = {k.removeprefix("model."): v for k, v in load_file(weights).items()}
    pointers = {v.data_ptr(): k for k, v in net.state_dict().items() if k in params}
    for k, v in net.state_dict().items():
        if k not in params and v.data_ptr() in pointers:
            params[k] = params[pointers[v.data_ptr()]]
    net.load_state_dict(params, strict=True)
    return net.eval().cuda()


@torch.no_grad()
def infer(model, rgb, width):
    size = (width * 3 // 4, width)
    images = torch.as_tensor(rgb, device="cuda", dtype=torch.float32) / 255
    inputs = F.interpolate(
        images.permute(0, 3, 1, 2),
        size=size,
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp_(0, 1)
    mean = inputs.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = inputs.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(((inputs - mean) / std)[None])
    z = out.depth[0].float().contiguous()
    e = torch.eye(4, device="cuda").repeat(len(z), 1, 1)
    e[:, :3] = out.extrinsics[0, :, :3]
    k = out.intrinsics[0].float().clone()
    k[:, 0] *= W / size[1]
    k[:, 1] *= H / size[0]
    if (
        not all(torch.isfinite(t).all() for t in (z, e, k))
        or z.min() <= 0
        or (k[:, [0, 1], [0, 1]] <= 0).any()
    ):
        raise ValueError("Invalid Large geometry")
    factor = 2 / z.median()
    e[:, :3, 3] *= factor
    return images, k, e, z * factor
