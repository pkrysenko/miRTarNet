from datasets import Dataset

def seq_to_kmers(seq, k=4):
    """Превращает сплошную РНК в строку перекрывающихся 4-меров с пробелами"""
    if not isinstance(seq, str) or len(seq) < k:
        return ""
    return " ".join([seq[i : i + k] for i in range(len(seq) - k + 1)])

def prepare_hf_dataset(data, tokenizer, max_len_mirna=32, max_len_gene=1024, k=4, num_proc=4, keep_in_memory=False):
    """
    Конвертирует данные в Hugging Face Dataset и токенизирует батчами.
    """
    if isinstance(data, Dataset):
        hf_dataset = data
    else:
        hf_dataset = Dataset.from_pandas(data.reset_index(drop=True))

    def tokenize_batch(batch):
        mirna_kmers = [seq_to_kmers(str(seq), k=k) for seq in batch["mirna_seq"]]
        gene_kmers = [seq_to_kmers(str(seq), k=k) for seq in batch["target_gene_seq"]]

        mirna_enc = tokenizer(
            mirna_kmers,
            max_length=max_len_mirna,
            padding="max_length",
            truncation=True,
        )
        gene_enc = tokenizer(
            gene_kmers,
            max_length=max_len_gene,
            padding="max_length",
            truncation=True,
        )

        return {
            "mirna_input_ids": mirna_enc["input_ids"],
            "mirna_mask": mirna_enc["attention_mask"],
            "gene_input_ids": gene_enc["input_ids"],
            "gene_mask": gene_enc["attention_mask"],
            "labels": [float(label) for label in batch["label"]],
        }

    tokenized_dataset = hf_dataset.map(
        tokenize_batch,
        batched=True,
        num_proc=num_proc,
        desc="Токенизация k-mers",
        remove_columns=hf_dataset.column_names,
        keep_in_memory=keep_in_memory,
    )
    tokenized_dataset.set_format(type="torch")
    
    return tokenized_dataset
