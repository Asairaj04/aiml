import os
os.environ["USE_TF"] = "0"
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import Trainer, TrainingArguments
from datasets import Dataset
with open("corpus.txt", encoding="utf-8") as f:
texts = f.read().splitlines()
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
data = Dataset.from_dict({"text": texts})
data = data.map(lambda x: tokenizer(x["text"], truncation=True), batched=True,
remove_columns=["text"])
trainer = Trainer(model=model,
args=TrainingArguments(output_dir="results", num_train_epochs=2,
per_device_train_batch_size=2, report_to="none"),
train_dataset=data)
trainer.train()
prompt = tokenizer("Artificial intelligence", return_tensors="pt")
output = model.generate(**prompt, max_new_tokens=50, pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output[0], skip_special_tokens=True))