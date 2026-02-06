from my.trainer.arguments import MyTrainingArguments

def build_my_dataloader(training_args: MyTrainingArguments, tokenizer):

    def my_collator(examples):
        tokenized_text = tokenizer(
            [e["text"] for e in examples],
            truncation=True,
            max_length=training_args.max_sequence_length,
            padding="max_length",
            return_tensors="pt",
        )

        labels = tokenized_text.input_ids.clone()
        if tokenizer.pad_token_id is not None:
            labels[labels == tokenizer.pad_token_id] = -100

        return {
            **tokenized_text,
            "labels": labels,
        }

    return my_collator

