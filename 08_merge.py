import modal 

app = modal.App('qwen-ft-08-merge')
image = modal.Image.debian_slim(python_version = '3.12').pip_install_from_requirements('requirements.txt')

hf_cache = modal.Volume.from_name('hf-cache', create_if_missing = True)
results = modal.Volume.from_name('results', create_if_missing = True)

MODEL = 'Qwen/Qwen3.5-4B'
OUT = '/results/sft-merged'

@app.function(image = image, memory = 32768, timeout = 3600,
              volumes = {'/root/.cache/huggingface': hf_cache, '/results': results})

def merge():
    import os, shutil, torch 
    from huggingface_hub import snapshot_download 
    from peft import PeftModel 
    from transformers import AutoModelForImageTextToText
    
    base = AutoModelForImageTextToText.from_pretrained(MODEL, dtype = torch.bfloat16)
    model = PeftModel.from_pretrained(base, '/results/sft-lora').merge_and_unload()
    model.save_pretrained(OUT)
    
    src = snapshot_download(MODEL)
    for f in os.listdir(src):
        if not f.endswith('.safetensors') and f not in ('config.json', 'model.safetensors.index.json'):
            shutil.copy(os.path.join(src, f), OUT)
            
    results.commit()
    print('RESULT merged:', sorted(os.listdir(OUT))) 
    
@app.local_entrypoint()
def main():
    merge.remote()