import copy
import importlib.util
import os
from argparse import ArgumentParser, Namespace

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint


_CUSTOM_EXP = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "bev_height_lss_r50_lane_finetune.py",
    )
)
_SPEC = importlib.util.spec_from_file_location("bevheight_lane_custom", _CUSTOM_EXP)
_CUSTOM = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_CUSTOM)


def make_rsm_backbone_conf(no_imagenet_pretrain=False):
    conf = copy.deepcopy(_CUSTOM._BASE.backbone_conf)
    conf["x_bound"] = [-120.0, 200.0, 0.8]
    conf["y_bound"] = [-120.0, 200.0, 0.8]
    if no_imagenet_pretrain:
        conf["img_backbone_conf"].pop("init_cfg", None)
    return conf


def make_rsm_head_conf():
    conf = copy.deepcopy(_CUSTOM._BASE.head_conf)
    pc_range = [-120.0, -120.0, -5.0, 200.0, 200.0, 3.0]
    post_range = [-120.0, -120.0, -10.0, 200.0, 200.0, 10.0]
    conf["bbox_coder"]["post_center_range"] = post_range
    conf["bbox_coder"]["pc_range"] = pc_range
    conf["train_cfg"]["point_cloud_range"] = pc_range
    conf["train_cfg"]["grid_size"] = [1600, 1600, 1]
    conf["train_cfg"]["min_radius"] = 0
    conf["train_cfg"]["point_heatmap_radius"] = {
        "car": 1,
        "truck": 1,
        "bus": 1,
        "bicycle": 0,
        "pedestrian": 0,
    }
    conf["test_cfg"]["post_center_limit_range"] = post_range
    return conf


class BEVHeightRSM29TrainModel(_CUSTOM.BEVHeightLaneFinetuneModel):
    def __init__(
        self,
        no_imagenet_pretrain=False,
        backbone_conf=None,
        head_conf=None,
        pretrained_ckpt="",
        default_root_dir="./outputs/bev_height_rsm_29_point_train",
        finetune_lr=2e-4,
        batch_size_per_device=1,
        data_root="data/rsm_20260611_29",
        **kwargs,
    ):
        super().__init__(
            data_root=data_root,
            batch_size_per_device=batch_size_per_device,
            backbone_conf=backbone_conf or make_rsm_backbone_conf(no_imagenet_pretrain),
            head_conf=head_conf or make_rsm_head_conf(),
            default_root_dir=default_root_dir,
            pretrained_ckpt=None if str(pretrained_ckpt).lower() in ("", "none", "null") else pretrained_ckpt,
            finetune_lr=finetune_lr,
            **kwargs,
        )
        self.no_imagenet_pretrain = no_imagenet_pretrain

    @staticmethod
    def add_model_specific_args(parent_parser):
        parent_parser.add_argument(
            "--pretrained_ckpt",
            type=str,
            default="",
            help="Optional BEVHeight checkpoint. Empty/none means train without a BEVHeight checkpoint.",
        )
        parent_parser.add_argument("--finetune_lr", type=float, default=2e-4)
        parent_parser.add_argument("--freeze_img_backbone", action="store_true")
        parent_parser.add_argument(
            "--no_imagenet_pretrain",
            action="store_true",
            help="Remove torchvision ImageNet initialization from the image backbone.",
        )
        return parent_parser


def main(args: Namespace) -> None:
    if args.seed is not None:
        pl.seed_everything(args.seed)
    print(args)
    model = BEVHeightRSM29TrainModel(**vars(args))
    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(args.default_root_dir, "checkpoints"),
        filename="{epoch}",
        every_n_epochs=1,
        save_last=True,
        save_top_k=-1,
    )
    trainer = pl.Trainer.from_argparse_args(args, callbacks=[checkpoint_callback])
    trainer.fit(model)


def run_cli():
    parent_parser = ArgumentParser(add_help=True)
    parent_parser = pl.Trainer.add_argparse_args(parent_parser)
    parent_parser.add_argument("-b", "--batch_size_per_device", type=int, default=1)
    parent_parser.add_argument("--data_root", type=str, default="data/rsm_20260611_29")
    parent_parser.add_argument("--seed", type=int, default=0)
    parser = BEVHeightRSM29TrainModel.add_model_specific_args(parent_parser)
    parser.set_defaults(
        profiler="simple",
        deterministic=False,
        max_epochs=50,
        accelerator=None,
        num_sanity_val_steps=0,
        gradient_clip_val=5,
        limit_val_batches=1.0,
        enable_checkpointing=True,
        precision=32,
        default_root_dir="./outputs/bev_height_rsm_29_point_train",
    )
    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    run_cli()
