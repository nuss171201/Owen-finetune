import modal 

app = modal.App('qwen-ft-03-baseline-eval')
image = modal.Image.debian_slim(python_version = '3.12').pip_install(
    'vllm == 0.35.0',
    'math-verify == 0.9.0',
    'datasets == 5.2.0'
)

hf_cache = modal.Volume.from_name('hf-cache', create_if_missing =True)

MODEL = 'Qwen/Qwen3.5-4B'
PROMPT = 'Solve the problem. Put the final answer \\boxed{{}},\n\n{q}'

@app.function(gpu = 'H100',
              image = image,
              timeout = 3600,
              volumes = {'/root/.cache/huggingface': hf_cache})

def evaluate():
    import statistics
    from datasets import load_dataset 
    from math_verify import parse, verify 
    from vllm import LLM, SamplingParams
    
    gsm = load_dataset('openai/gsm8k', 'main', split = 'test')
    math500 = load_dataset('HuggingFaceH4/MATH-500', split = 'test')
    sets = {
        'gsm8k': ([r['question'] for r in gsm], [r['answer'].split('####')[-1].strip() for r in gsm]),
        'math': ([[r['problem'] for r in math500], [r['answer'] for r in math500]])
    }
    
    llm = LLM(MODEL, max_model_len = 8192)
    for name, (qs, golds) in sets.items():
        msgs = [[{'role': 'user', 'content': PROMPT.format(q = q)}] for q in qs]
        scores = []
        for seed in (0, 1, 2):
            sp = SamplingParams(temperature = 0.6, top_p = 0.95, max_tokens = 4096, seed = seed)
            outs = llm.chat(msgs, sp, chat_template_kwargs = {'enable_thinking': False})

            correct = sum(verify(parse(g), parse(o.outputs[0].text)) for g, o in zip(golds, outs))
            scores.append(100 * correct / len(qs))
            
        print(f'RESULT {name}: {statistics.mean(scores):.1f} ± {statistics.stdev(scores):.1f}  {scores}')
        hf_cache.commit()
            
@app.local_entrypoint()
def main():
    evaluate.remote()