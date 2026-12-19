import modal 

app = modal.App('qwen-ft')
image = modal.Image.debian_slim(python_version = '3.12').pip_install_from_requirements('requirements.txt')

@app.function(gpu = 'L4', image = image, timeout = 600)
def check():
    import torch 
    print(torch.__version__, torch.cuda.get_device_name(0))
    
    
    
@app.local_entrypoint()
def main():
    check.remote()