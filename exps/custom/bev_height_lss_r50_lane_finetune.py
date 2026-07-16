import importlib.util
import os
from argparse import ArgumentParser, Namespace
from functools import partial

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch.optim.lr_scheduler import MultiStepLR


_BASE_EXP = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "dair-v2x",
        "bev_height_lss_r50_864_1536_128x128_140.py",
    )
)
_SPEC = importlib.util.spec_from_file_location("bevheight_dair_r50_140", _BASE_EXP)
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


class BEVHeightLaneFinetuneModel(_BASE.BEVHeightLightningModel):
    def __init__(
        self,
        gpus: int = 1,
        data_root="data/lane_custom/",
        eval_interval=1,
        batch_size_per_device=2,
        class_names=_BASE.CLASSES,
        backbone_conf=_BASE.backbone_conf,
        head_conf=_BASE.head_conf,
        ida_aug_conf=_BASE.ida_aug_conf,
        default_root_dir="./outputs/bev_height_lane_finetune",
        pretrained_ckpt=None,
        finetune_lr=2e-5,
        freeze_img_backbone=False,
        **kwargs,
    ):
        super().__init__(
            gpus=gpus,
            data_root=data_root,
            eval_interval=eval_interval,
            batch_size_per_device=batch_size_per_device,
            class_names=class_names,
            backbone_conf=backbone_conf,
            head_conf=head_conf,
            ida_aug_conf=ida_aug_conf,
            default_root_dir=default_root_dir,
            **kwargs,
        )
        self.evaluator = None
        self.pretrained_ckpt = pretrained_ckpt
        self.finetune_lr = finetune_lr
        self.freeze_img_backbone = freeze_img_backbone

        if pretrained_ckpt:
            self._load_pretrained_weights(pretrained_ckpt)
        if freeze_img_backbone:
            for param in self.model.backbone.img_backbone.parameters():
                param.requires_grad = False

    def _load_pretrained_weights(self, ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint)

        model_state = {}
        for key, value in state_dict.items():
            if key.startswith("model."):
                model_state[key[len("model."):]] = value
            else:
                model_state[key] = value

        missing, unexpected = self.model.load_state_dict(model_state, strict=False)
        print(f"Loaded pretrained weights from {ckpt_path}")
        print(f"Missing keys: {len(missing)}")
        print(f"Unexpected keys: {len(unexpected)}")

    def _loss_step(self, batch):
        sweep_imgs, mats, _, _, gt_boxes, gt_labels = batch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for key, value in mats.items():
            mats[key] = value.to(device)
        sweep_imgs = sweep_imgs.to(device)
        gt_boxes = [gt_box.to(device) for gt_box in gt_boxes]
        gt_labels = [gt_label.to(device) for gt_label in gt_labels]

        preds = self(sweep_imgs, mats)
        if isinstance(self.model, torch.nn.parallel.DistributedDataParallel):
            targets = self.model.module.get_targets(gt_boxes, gt_labels)
            loss = self.model.module.loss(targets, preds)
        else:
            targets = self.model.get_targets(gt_boxes, gt_labels)
            loss = self.model.loss(targets, preds)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self._loss_step(batch)
        self.log("train_detection_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._loss_step(batch)
        self.log("val_detection_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def test_step(self, batch, batch_idx):
        return self.validation_step(batch, batch_idx)

    def validation_epoch_end(self, validation_step_outputs):
        return None

    def test_epoch_end(self, test_step_outputs):
        return None

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.finetune_lr,
            weight_decay=1e-7,
        )
        scheduler = MultiStepLR(optimizer, [6, 9])
        return [[optimizer], [scheduler]]

    def train_dataloader(self):
        train_dataset = _BASE.NuscMVDetDataset(
            ida_aug_conf=self.ida_aug_conf,
            classes=self.class_names,
            data_root=self.data_root,
            info_path=os.path.join(self.data_root, "lane_infos_train.pkl"),
            is_train=True,
            use_cbgs=self.data_use_cbgs,
            img_conf=self.img_conf,
            num_sweeps=self.num_sweeps,
            sweep_idxes=self.sweep_idxes,
            key_idxes=self.key_idxes,
            return_depth=False,
        )
        return torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.batch_size_per_device,
            num_workers=4,
            drop_last=True,
            shuffle=True,
            collate_fn=partial(_BASE.collate_fn, is_return_depth=False),
            sampler=None,
        )

    def val_dataloader(self):
        val_dataset = _BASE.NuscMVDetDataset(
            ida_aug_conf=self.ida_aug_conf,
            classes=self.class_names,
            data_root=self.data_root,
            info_path=os.path.join(self.data_root, "lane_infos_val.pkl"),
            is_train=False,
            img_conf=self.img_conf,
            num_sweeps=self.num_sweeps,
            sweep_idxes=self.sweep_idxes,
            key_idxes=self.key_idxes,
            return_depth=False,
        )
        return torch.utils.data.DataLoader(
            val_dataset,
            batch_size=self.batch_size_per_device,
            shuffle=False,
            collate_fn=_BASE.collate_fn,
            num_workers=4,
            sampler=None,
        )

    @staticmethod
    def add_model_specific_args(parent_parser):
        parent_parser.add_argument(
            "--pretrained_ckpt",
            type=str,
            default="./outputs/bev_height_lss_r50_864_1536_128x128/checkpoints/epoch=99.ckpt",
            help="Checkpoint to initialize model weights for fine-tuning.",
        )
        parent_parser.add_argument(
            "--finetune_lr",
            type=float,
            default=2e-5,
            help="Learning rate used for lane fine-tuning.",
        )
        parent_parser.add_argument(
            "--freeze_img_backbone",
            action="store_true",
            help="Freeze the image backbone during early fine-tuning.",
        )
        return parent_parser


def main(args: Namespace) -> None:
    if args.seed is not None:
        pl.seed_everything(args.seed)
    print(args)

    model = BEVHeightLaneFinetuneModel(**vars(args))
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
    parent_parser.add_argument("-b", "--batch_size_per_device", type=int, default=2)
    parent_parser.add_argument("--data_root", type=str, default="data/lane_custom/")
    parent_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for initializing training.",
    )
    parser = BEVHeightLaneFinetuneModel.add_model_specific_args(parent_parser)
    parser.set_defaults(
        profiler="simple",
        deterministic=False,
        max_epochs=10,
        accelerator="ddp",
        num_sanity_val_steps=0,
        gradient_clip_val=5,
        limit_val_batches=1.0,
        enable_checkpointing=True,
        precision=32,
        default_root_dir="./outputs/bev_height_lane_finetune",
    )
    args = parser.parse_args()
    main(args)


if __name__ == "__main__":
    run_cli()
