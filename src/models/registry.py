from src.models.segformer import SegFormerSurfaceGuard
from src.models.unetpp import UNetPlusPlus
from src.models.unet import UNet
from src.models.convnext import ConvNeXtFPN

_SEG = dict(family="segformer", model_name="nvidia/mit-b2", input_scale=1.0, decoder_dim=256,
            normalize_input=True, fuse_norm_act=True)

MODEL_SETTINGS = {
    "v1":    {**_SEG, "decoder_dim": 512, "normalize_input": False, "fuse_norm_act": False,
              "checkpoint": "segformer_b2_best.pth"},
    "v2":    {**_SEG, "checkpoint": "segformer_b2_v2_best.pth"},
    "v2_1":  {**_SEG, "checkpoint": "segformer_b2_v2_1_best.pth"},
    "v3":    {**_SEG, "checkpoint": "segformer_b2_v3_best.pth"},
    "b2_2x": {**_SEG, "input_scale": 2.0, "checkpoint": "segformer_b2_2x_best.pth"},
    "b3_2x": {**_SEG, "model_name": "nvidia/mit-b3", "input_scale": 2.0,
              "checkpoint": "segformer_b3_v1_best.pth"},
    "unetpp_r34": dict(family="unetpp", encoder_name="resnet34",
                       checkpoint="unetpp_finetuned_v1_best.pth"),
    "unet_v3":       dict(family="unet", base_channels=32, residual=False, bottleneck_attention=False,
                          normalize_input=False, checkpoint="best_unet_v3.pth"),
    "res_unet_attn": dict(family="unet", base_channels=32, residual=True, bottleneck_attention=True,
                          normalize_input=True, checkpoint="res_unet_attn_best.pth"),
    "convnext_fpn": dict(family="convnext", encoder_name="convnext_tiny.fb_in1k",
                         checkpoint="convnext_fpn_best.pth"),
    "convnext_fpn_2x": dict(family="convnext", encoder_name="convnext_tiny.fb_in1k",
                            input_scale=2.0, checkpoint="convnext_fpn_2x_best.pth"),
    "ens_b2x_cnx2x": dict(family="ensemble", members=("b2_2x", "convnext_fpn_2x"),
                          checkpoint="n/a (ensemble)"),
    "ens3_unet": dict(family="ensemble", members=("ens_b2x_cnx2x", "res_unet_attn"),
                      checkpoint="n/a (ensemble)"),
    "b4_1x": {**_SEG, "model_name": "nvidia/mit-b4",
              "checkpoint": "../segformer_b4/seg_b4_1x_rollback_s42_best.pth"},
}


def build_model(s):
    """Architecture only; weights come from the checkpoint via load_model."""
    if s["family"] == "unet":
        return UNet(in_channels=3, num_classes=4, base_channels=s["base_channels"], residual=s["residual"],
                    bottleneck_attention=s["bottleneck_attention"], normalize_input=s["normalize_input"])
    if s["family"] == "unetpp":
        return UNetPlusPlus(encoder_name=s["encoder_name"], encoder_weights=None,
                            num_classes=4, normalize_input=True)
    if s["family"] == "convnext":
        return ConvNeXtFPN(encoder_name=s["encoder_name"], pretrained=False, num_classes=4,
                           input_scale=s.get("input_scale", 1.0))
    return SegFormerSurfaceGuard(model_name=s["model_name"], num_classes=4, dropout=0.1,
                                 pretrained=False, freeze_encoder=False,
                                 decoder_dim=s["decoder_dim"], normalize_input=s["normalize_input"],
                                 fuse_norm_act=s["fuse_norm_act"], input_scale=s["input_scale"])