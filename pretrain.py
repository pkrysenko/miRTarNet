import os
import hydra
from omegaconf import DictConfig
import pandas as pd

from datasets import Dataset, DatasetDict
from transformers import (
    PreTrainedTokenizerFast,
    RobertaForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
import logging
import torch

logger = logging.getLogger(__name__)


def seq_to_kmers(seq, k=4):
    """Превращает сплошную РНК в строку перекрывающихся 4-меров с пробелами"""
    # Если попался NaN или огрызок меньше k
    if not isinstance(seq, str) or len(seq) < k:
        return ""
    # Идем скользящим окном в 1 букву
    return " ".join([seq[i : i + k] for i in range(len(seq) - k + 1)])


def print_model_info(model, config):
    logger.info("\n" + "═" * 60)
    logger.info("🧬 АРХИТЕКТУРА МОДЕЛИ: Мирна Альбертовна 2.0")
    logger.info("═" * 60)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model_size_mb = total_params * 4 / (1024**2)

    logger.info("📊 СТАТИСТИКА ПАРАМЕТРОВ:")
    logger.info(f"  • Всего параметров:       {total_params:,}")
    logger.info(f"  • Обучаемых параметров:   {trainable_params:,}")
    logger.info(
        f"  • % обучаемых:            {(trainable_params / total_params) * 100:.2f}%"
    )
    logger.info("\n⚙️  КОНФИГУРАЦИЯ ТРАНСФОРМЕРА:")
    logger.info(f"  • Размер словаря (vocab): {config.vocab_size}")
    logger.info(f"  • Скрытая размерность:    {config.hidden_size}")
    logger.info(f"  • Количество слоев:       {config.num_hidden_layers}")
    logger.info(f"  • Голов внимания (Heads): {config.num_attention_heads}")
    logger.info(f"  • Max Sequence Length:    {config.max_position_embeddings - 2}")
    logger.info("\n💾 ОЦЕНКА ПАМЯТИ:")
    logger.info(f"  • Вес модели (float32):   ~{model_size_mb:.2f} MB")
    logger.info(
        f"  • Требуется VRAM (train): ~{model_size_mb * 5:.2f} MB (зависит от батча)"
    )
    logger.info("═" * 60)
    logger.info("\n")


def get_unique_texts(df_path):
    """Вытаскивает уникальные последовательности из гигантского CSV"""
    logger.info(f"⏳ Читаем CSV: {df_path}...")

    # Читаем ТОЛЬКО нужные текстовые колонки, экономим память
    df = pd.read_csv(df_path, usecols=["mirna_seq", "target_gene_seq"])

    # Сразу собираем в множества, убивая дубликаты
    mirnas = set(df["mirna_seq"].dropna().unique())
    genes = set(df["target_gene_seq"].dropna().unique())

    # Битовое объединение множеств работает мгновенно
    return list(mirnas | genes)


def train_and_save_tokenizer(texts, vocab_size, save_path, k=4):
    logger.info("🧠 Генерируем k-меры и обучаем WordLevel токенизатор...")

    # Переводим сырые тексты в k-меры с пробелами
    kmer_texts = [seq_to_kmers(t, k) for t in texts]

    # Инициализируем WordLevel (бьет строго по пробелам, никакого жадного склеивания)
    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    special_tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]

    # Тренируем словарь
    trainer_word = trainers.WordLevelTrainer(special_tokens=special_tokens)
    tokenizer.train_from_iterator(kmer_texts, trainer=trainer_word)

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        mask_token="<mask>",
    )

    import os

    os.makedirs(save_path, exist_ok=True)
    hf_tokenizer.save_pretrained(save_path)
    logger.info(f"✅ K-mer токенизатор сохранен в {save_path}")
    return hf_tokenizer


class KmerSpanDataCollator(DataCollatorForLanguageModeling):
    """
    Кастомный Collator для перекрывающихся K-меров.
    Если маскирует токен, то маскирует сразу k токенов подряд,
    чтобы убить чит-код перекрытия.
    """

    def __init__(self, tokenizer, mlm_probability=0.15, k=4):
        # Инициализируем стандартный collator
        super().__init__(tokenizer=tokenizer, mlm=True, mlm_probability=mlm_probability)
        self.k = k

    def torch_mask_tokens(
        self, inputs: torch.Tensor, special_tokens_mask=None, **kwargs
    ):
        labels = inputs.clone()

        # Снижаем базовую вероятность, так как мы будем "раздувать" каждую маску в 4 раза
        adjusted_prob = self.mlm_probability / self.k
        probability_matrix = torch.full(
            labels.shape, adjusted_prob, device=inputs.device
        )

        if special_tokens_mask is None:
            special_tokens_mask = [
                self.tokenizer.get_special_tokens_mask(
                    val, already_has_special_tokens=True
                )
                for val in labels.tolist()
            ]
            special_tokens_mask = torch.tensor(
                special_tokens_mask, dtype=torch.bool, device=inputs.device
            )
        else:
            special_tokens_mask = special_tokens_mask.bool()

        # Запрещаем маскировать спецтокены (<s>, <pad>, </s>)
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)

        # Кидаем кубик (True там, где будет старт маски)
        masked_indices = torch.bernoulli(probability_matrix).bool()

        # МАГИЯ SPAN MASKING: Растягиваем маску на k токенов вправо
        expanded_mask = masked_indices.clone()
        for step in range(1, self.k):
            shifted = torch.roll(masked_indices, shifts=step, dims=1)
            # Убираем перенос с конца строки в начало
            shifted[:, :step] = False
            expanded_mask = expanded_mask | shifted

        # Еще раз убеждаемся, что случайно не наехали маской на <pad> при сдвиге
        expanded_mask.masked_fill_(special_tokens_mask, value=False)

        # Все, что не замаскировано, в лосс не идет (-100)
        labels[~expanded_mask] = -100

        # Заменяем токены на [MASK]
        inputs[expanded_mask] = self.tokenizer.convert_tokens_to_ids(
            self.tokenizer.mask_token
        )

        return inputs, labels


@hydra.main(version_base="1.3", config_path="configs", config_name="mlm_pretrain")
def main(cfg: DictConfig):
    from hydra.core.hydra_config import HydraConfig

    current_run_dir = HydraConfig.get().runtime.output_dir

    os.environ["WANDB_DIR"] = current_run_dir
    os.environ["WANDB_PROJECT"] = "mirTarDL_mlm_pretrain"

    logger.info("📥 Чтение данных...")
    train_texts = get_unique_texts(hydra.utils.to_absolute_path(cfg.paths.train_data))
    val_texts = get_unique_texts(hydra.utils.to_absolute_path(cfg.paths.val_data))

    abs_tok_dir = hydra.utils.to_absolute_path(cfg.paths.tokenizer_dir)
    if os.path.exists(abs_tok_dir) and os.listdir(abs_tok_dir):
        logger.info(f"⚙️ Загрузка готового токенизатора из {abs_tok_dir}...")
        tokenizer = PreTrainedTokenizerFast.from_pretrained(abs_tok_dir)
    else:
        tokenizer = train_and_save_tokenizer(
            train_texts, cfg.model_config.vocab_size, abs_tok_dir, k=cfg.kmer.k
        )

    raw_datasets = DatasetDict(
        {
            "train": Dataset.from_dict({"text": train_texts}),
            "val": Dataset.from_dict({"text": val_texts}),
        }
    )

    # ИСПРАВЛЕННАЯ ФУНКЦИЯ ТОКЕНИЗАЦИИ (Sliding Window)
    def tokenize_function(examples):
        # 1. Перед токенизацией нарезаем батч строк на k-меры с пробелами
        kmers_batch = [seq_to_kmers(seq, k=cfg.kmer.k) for seq in examples["text"]]

        # 2. Отдаем токенизатору уже "пробельные" строки
        result = tokenizer(
            kmers_batch,
            truncation=True,
            max_length=cfg.training.max_seq_length,
            stride=cfg.kmer.stride,
            return_overflowing_tokens=True,
            padding="max_length",
        )
        return {
            "input_ids": result["input_ids"],
            "attention_mask": result["attention_mask"],
        }

    logger.info("⏳ Токенизация и нарезка на чанки (train и val)...")
    tokenized_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        num_proc=cfg.kmer.num_proc,
        remove_columns=[
            "text"
        ],  # Обязательно удаляем оригинальную колонку, так как число строк увеличится
    )

    config = hydra.utils.instantiate(
        cfg.model_config,
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = RobertaForMaskedLM(config)

    print_model_info(model, config)

    data_collator = KmerSpanDataCollator(
        tokenizer=tokenizer,
        mlm_probability=cfg.training.mlm_probability,
        k=cfg.kmer.k,  # Размер твоего k-мера
    )
    training_args = TrainingArguments(
        output_dir=current_run_dir,
        **cfg.training_args
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["val"],
    )

    logger.info("🚀 Старт MLM обучения...")
    trainer.train()

    logger.info(f"💾 Сохранение лучшей модели в {current_run_dir}/best_model...")
    trainer.save_model(os.path.join(current_run_dir, "best_model"))
    tokenizer.save_pretrained(os.path.join(current_run_dir, "best_model"))
    logger.info("🎉 Претрейн успешно завершен!")


if __name__ == "__main__":
    main()
