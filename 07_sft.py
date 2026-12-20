import modal 

app = modal.App('qwen-ft-07-sft')
image = modal.Image.debian_slim(python_version = '3.12').pip_install_from_requirements('requirements.txt').pip_install('flash-linear-attention == 0.6.2')

hf_cache = modal.Volume.from_name('hf-cache', create_if_missing = True)
results = modal.Volume.from_name('results', create_if_missing = True)

MODEL = 'Qwen/Qwen3.5-4B'
SMOKE = False

@app.function(gpu = 'H100', image = image, timeout = 3 * 3600, 
              volumes = {'/root/.cache/huggingface': hf_cache, '/results': results})

def train():
    import torch 
    from datasets import load_dataset 
    from peft import LoraConfig 
    from transformers import AutoTokenizer 
    from trl import SFTConfig, SFTTrainer 
    

    data = load_dataset('json', data_files = '/results/distill_full.jsonl', split = 'train')
    data = data.shuffle(seed = 0).select(range(5000))
    tok = AutoTokenizer.from_pretrained(MODEL)
    
    cfg = SFTConfig(
        output_dir = '/results/sft-lora',
        num_train_epochs = 1,
        max_steps = 5 if SMOKE else -1,
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = 4,
        learning_rate = 1e-4,
        max_length = 3072,
        bf16 = True,
        gradient_checkpointing = True,
        logging_steps = 5,
        save_strategy = 'no',
        report_to = 'none',
    )
    
    lora = LoraConfig(r = 16,
                      lora_alpha = 32,
                      target_modules = 'all-linear',
                      task_type = 'CAUSAL_LM')
    
    trainer = SFTTrainer(model = MODEL,
                         args = cfg,
                         train_dataset = data,
                         peft_config = lora,
                         processing_class = tok)
    
    out = trainer.train()
    
    print(f'RESULT steps {out.global_step}, sec/step {out.metrics['train_runtime'] / out.global_step:.2f},'
          f'peak GB {torch.cuda.max_memory_allocated() / 1e9:.1f}, loss {out.training_loss:.3f}')
    
    if not SMOKE:
        trainer.save_model('/results/sft-lora')
        results.commit()
        
@app.local_entrypoint()
def main():
    train.remote()