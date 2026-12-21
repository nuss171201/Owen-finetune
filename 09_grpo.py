import modal 

app = modal.App('qwen-ft-09-grpo')

image = modal.Image.debian_slim(python_version = '3.12').pip_install(
    'vllm == 0.35.0', 'trl == 1.20', 'peft == 0.22.0', 'transformers == 5.25.1',
    'accelerate == 1.16.0', 'datasets == 5.2.0', 'math-verify == 0.9.0',
    'flash-linear-attention == 0.6.2',
)

hf_cache = modal.Volume.from_name('hf-cache', create_if_missing = True)
results = modal.Volume.from_name('results', create_if_missing = True)

MODEL = '/results/sft-merged' 
PROMPT = 'Solve the problem step by step. Put the final answer in \\boxed{{}}.\n\n{q}'
SMOKE = False 

@app.function(gpu = 'H100', image = image, timeout = 4 * 3600,
              volumes = {'/root/.cache/huggingface': hf_cache, '/results': results})

def train():
    import time, torch 
    from datasets import load_dataset 
    from peft import LoraConfig 
    from transformers import AutoTokenizer 
    from trl import GRPOConfig, GRPOTrainer 
    from trl.rewards import accuracy_reward 
    
    data = load_dataset('DigitalLearningGmbH/MATH-lighteval', split = 'train')
    data = data.filter(lambda r: r['level'] in ('Level 3', 'Level 4', 'Level 5'))
    data = data.shuffle(seed = 0).map(lambda r: {'prompt': [{'role': 'user', 'content': PROMPT.format(q = r['problem'])}],
        'solution': r['solution']
    })
    
    # small bonus using \boxed{} at all 
    def format_reward(completions, **kwargs):
        return [0.1 if '\\boxed{' in c[0]['content'] else 0.0 for c in completions]
    
    cfg = GRPOConfig(
        output_dir = '/results/grpo-lora',
        max_steps = 5 if SMOKE else 250,    
        per_device_train_batch_size = 16,
        gradient_accumulation_steps = 4,
        num_generations = 8,
        max_completion_length = 2048,
        mask_truncated_completions = True,
        learning_rate = 1e-5,
        bf16 = True,
        gradient_checkpointing = True,
        model_init_kwargs = {'dtype': torch.bfloat16},
        chat_template_kwargs ={'enable_thinking': False},
        use_vllm = True,
        vllm_mode = 'colocate',
        vllm_gpu_memory_utilization = 0.35,
        vllm_max_model_length = 4096,
        logging_steps = 1, 
        save_strategy = 'no' if SMOKE else 'steps', 
        save_steps = 50,
        report_to = 'none',
    )
    
    lora = LoraConfig(r = 16, lora_alpha = 32, target_modules = 'all-linear', task_type = 'CAUSAL_LM')
    
    trainer = GRPOTrainer(
        model = MODEL,
        reward_funcs = [accuracy_reward, format_reward],
        args = cfg,
        train_dataset = data, 
        peft_config = lora,
        processing_class = AutoTokenizer.from_pretrained(MODEL)
    )
    
    t = time.time()
    trainer.train()
    secs = (time.time() - t) / cfg.max_steps 
    logs = [l for l in trainer.state.log_history if 'reward' in l]
    print(f'RESULT steps {cfg.max_steps}, sec/step {secs:.1f}, '
          f'peak GB {torch.cuda.max_memory_allocated() /1e9:.2f}'
          f'reward first {logs[0]['reward']:.2f} last {logs[-1]['reward']:.2f}')
    
    if not SMOKE:
        trainer.save_model('/results/grpo-lora')
        results.commit()
        
        
@app.local_entrypoint()
def main():
    train.remote()