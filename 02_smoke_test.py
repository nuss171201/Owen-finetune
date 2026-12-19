import time 
import modal 

app = modal.App('qwen-ft-02-smoke-test')

image = modal.Image.debian_slim(python_version = '3.12').pip_install_from_requirements('requirements.txt')
hf_cache = modal.Volume.from_name('hf-cache',
                                  create_if_missing = True)

MODEL = 'Qwen/Qwen3.5-4B'

@app.function(gpu = 'H100',
              image = image,
              timeout = 1800,
              volumes = {'/root/.cache/huggingface': hf_cache})
              

def smoke():
    import torch 
    from datasets import load_dataset 
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer 
    from transformers import AutoTokenizer
    
    ds = load_dataset('trl-lib/Capybara', split = 'train[:200]')
    
    args = SFTConfig(
        output_dir = '/tmp/out',
        max_steps = 5,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        max_length = 1024,
        bf16 = True,
        gradient_checkpointing = True,
        logging_steps = 1,
        report_to = 'none',
    )
    
    peft = LoraConfig(r = 16,
                      lora_alpha = 32,
                      target_modules = 'all-linear',
                      task_type = 'CAUSAL_LM')
    
    tok = AutoTokenizer.from_pretrained(MODEL)
    
    trainer = SFTTrainer(model = MODEL,
                         args = args,
                         train_dataset = ds,
                         peft_config = peft,
                         processing_class = tok)
    
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    secs = (time.time() - t0) / 5
    mem = torch.cuda.max_memory_allocated() / 1e9
    
    hf_cache.commit()
    print(f'RESULT: {secs:.1f} s/step, peak memory {mem:.1f} GB')
    
@app.local_entrypoint()
def main():
    smoke.remote()