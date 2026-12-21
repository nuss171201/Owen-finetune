import json
import matplotlib.pyplot as plt

# 1) GRPO reward curve
log = json.load(open('trainer_state.json'))['log_history']
rows = [r for r in log if 'reward' in r]
plt.plot([r['step'] for r in rows], [r['reward'] for r in rows])
r = [x['reward'] for x in rows]
avg = [sum(r[max(0, i - 19):i + 1]) / len(r[max(0, i - 19):i + 1]) for i in range(len(r))]
plt.plot([x['step'] for x in rows], avg, color='red', label='20-step avg'); plt.legend()
plt.xlabel('step'); plt.ylabel('reward'); plt.title('GRPO reward')
plt.savefig('grpo_reward.png'); plt.clf()

# 2) Results bar chart
models = ['Base', 'SFT v2', 'GRPO']
math = [69.0, 72.7, 72.9]
mmlu = [70.5, 72.3, 71.8]
x = range(len(models))
plt.bar([i - 0.2 for i in x], math, 0.4, label='MATH-500')
plt.bar([i + 0.2 for i in x], mmlu, 0.4, label='MMLU')
plt.xticks(x, models); plt.ylim(60, 80); plt.legend()
plt.title('Qwen3.5-4B results'); plt.savefig('results.png')
print('saved grpo_reward.png, results.png')