import json

with open('predictions_converted.json', 'r') as f:
    converted = json.load(f)

with open('final_perdictions.json', 'r') as f:
    final = json.load(f)

assert len(converted) == len(final), "Length mismatch between converted and final files"

for i in range(len(final)):
    # copy the answer from converted to final template by sequential order
    final[i]['answer'] = converted[i]['answer']

with open('final_perdictions.json', 'w') as f:
    json.dump(final, f, indent=2)

print("Successfully written to final_perdictions.json")
