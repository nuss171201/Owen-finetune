import modal 

app = modal.App('qwen-ft-05-mmlu-eval')
image = modal.Image.debian_slim(python_version = '3.12').pip_install(
    'vllm == 0.35.0', 'math-verify == 0.9.0', 'datasets == 5.2.00'
)
hf_cache = modal.Volume.from_name('hf-cache', create_if_missing = True)

MODEL = 'Qwen/Qwen3.5-4B'
PROMPT = '{q}\n\nA. {a}\nB. {b}\nC. {c}\nD. {d}\n\nAnswer with only the letter (A, B, C or D).'

@app.function(gpu = 'H100', image = image, timeout = 3600,
              volumes = {'/root/.cache/huggingface': hf_cache})

def evaluate():
    from datasets import load_dataset 
    from vllm import LLM, SamplingParams 
    
    # 1000 random questions, alwayst the same ones (seed = 0)
    ds = load_dataset('cais/mmlu', 'all', split = 'test') \
        .shuffle(seed = 0) \
        .select(range(1000))
    
    msgs = []
    for r in ds:
        a, b, c, d = r['choices']
        msgs.append([{'role': 'user',
                      'content': PROMPT.format(q = r['question'], a = a, b = b, c = c, d = d)}])
        
    llm = LLM(MODEL, max_model_len = 4096)
    sp = SamplingParams(temperature = 0, max_tokens = 5)
    outs = llm.chat(msgs, sp, chat_template_kwargs = {'enable_thinking': False})
    
    correct = 0
    for r, o in zip(ds, outs):
        answer = o.outputs[0].text.strip()[:1].upper() 
        correct += answer == 'ABCD'[r['answer']]
        
    print(f'RESULT mmlu: {100 * correct /len(ds):.1f}% ({correct}/{len(ds)})')
    
@app.local_entrypoint()
def main():
    evaluate.remote()