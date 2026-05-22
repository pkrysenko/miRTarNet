import os
import hydra
from omegaconf import DictConfig
from datasets import load_dataset
from transformers import TrainingArguments, Trainer, PreTrainedTokenizerFast
import logging

# Импортируем наши классы
from src.models.cross_attn import MiRNAInteractionHF
from src.data.dataset import prepare_hf_dataset
from src.utils.metrics import compute_metrics

logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)


def print_model_info(model):
    logger.info("\n" + "═" * 60)
    logger.info("🧬 АРХИТЕКТУРА МОДЕЛИ: MiRNAInteractionHF (Fine-Tuning)")
    logger.info("═" * 60)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = total_params * 4 / (1024**2)

    logger.info("📊 СТАТИСТИКА ПАРАМЕТРОВ:")
    logger.info(f"  • Всего параметров:       {total_params:,}")
    logger.info(f"  • Обучаемых параметров:   {trainable_params:,}")
    if total_params > 0:
        logger.info(
            f"  • % обучаемых:            {(trainable_params / total_params) * 100:.2f}%"
        )
    logger.info("💾 ОЦЕНКА ПАМЯТИ:")
    logger.info(f"  • Вес модели (float32):   ~{model_size_mb:.2f} MB")
    logger.info("═" * 60)
    logger.info("\n")


@hydra.main(version_base="1.3", config_path="configs", config_name="stage2")
def main(cfg: DictConfig):
    # Инициализация Weights & Biases в текущей директории Hydra
    from hydra.core.hydra_config import HydraConfig

    current_run_dir = HydraConfig.get().runtime.output_dir
    os.environ["WANDB_DIR"] = current_run_dir
    os.environ["WANDB_PROJECT"] = "mirTarDL_bin_pretrain"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    # 1. Считываем пути из конфига, делая их абсолютными
    train_data_path = hydra.utils.to_absolute_path(cfg.paths.train_data)
    val_data_path = hydra.utils.to_absolute_path(cfg.paths.val_data)
    tokenizer_path = hydra.utils.to_absolute_path(cfg.paths.tokenizer_dir)
    pretrained_encoder_path = hydra.utils.to_absolute_path(cfg.paths.pretrained_encoder)

    # 2. Грузим токенизатор и данные
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_path)

    logger.info("📥 Загрузка датасетов (csv)...")
    keep_in_memory = cfg.training.get("keep_in_memory", False)
    raw_datasets = load_dataset(
        "csv",
        data_files={"train": train_data_path, "val": val_data_path},
        keep_in_memory=keep_in_memory
    )

    logger.info("⏳ Обработка тренировочной выборки...")
    train_dataset = prepare_hf_dataset(
        raw_datasets["train"], tokenizer, num_proc=cfg.training.num_workers, keep_in_memory=keep_in_memory
    )

    logger.info("⏳ Обработка валидационной выборки...")
    val_dataset = prepare_hf_dataset(
        raw_datasets["val"], tokenizer, num_proc=cfg.training.num_workers, keep_in_memory=keep_in_memory
    )

    # 3. Инициализируем модель
    model = MiRNAInteractionHF(
        pretrained_model_path=pretrained_encoder_path,
        hidden_size=cfg.model.hidden_size,
        num_heads=cfg.model.num_heads,
        dropout=cfg.model.dropout,
        num_decoder_layers=cfg.model.num_decoder_layers,
    )

    print_model_info(model)

    # 4. Двухскоростной оптимизатор (чтобы голова не сломала энкодер)
    encoder_params = model.encoder.parameters()
    head_params = (
        list(model.cross_attention.parameters())
        + list(model.classifier.parameters())
        + list(model.mirna_conformer.parameters())
        + list(model.gene_conformer.parameters())
        + list(model.pooler.parameters())
    )

    param_groups = [
        {"params": encoder_params, "lr": cfg.training.learning_rate * 0.1},
        {"params": head_params, "lr": cfg.training.learning_rate},
    ]

    optimizer_cls = hydra.utils.get_class(cfg.optimizer._target_)
    optimizer_kwargs = {k: v for k, v in cfg.optimizer.items() if k != "_target_"}
    optimizer = optimizer_cls(param_groups, **optimizer_kwargs)

    # Расписание Learning Rate (Cosine с вармапом)
    total_steps = (
        len(train_dataset) // cfg.training_args.per_device_train_batch_size
    ) * cfg.training_args.num_train_epochs
    scheduler = hydra.utils.instantiate(
        cfg.scheduler, optimizer=optimizer, num_training_steps=total_steps
    )

    # 5. Аргументы обучения
    training_args = TrainingArguments(
        output_dir=current_run_dir,  # Checkpoints directly into hydra run dir
        dataloader_num_workers=cfg.training.num_workers,
        **cfg.training_args,
    )

    # 6. Собираем Trainer и запускаем
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        optimizers=(optimizer, scheduler),  # Передаем наши кастомные оптимизаторы
    )

    logger.info(
        f"🚀 Старт обучения через HF Trainer. Логи и модели в: {current_run_dir}"
    )
    trainer.train()

    # Save final model
    logger.info("💾 Сохранение лучшей модели...")
    trainer.save_model(os.path.join(current_run_dir, "best_model"))


if __name__ == "__main__":
    main()
