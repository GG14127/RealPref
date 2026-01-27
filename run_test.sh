#!/bin/bash

# gpt-5-2025-08-07 Done
# gpt-5-mini-2025-08-07 Done
# qwen/qwen3-235b-a22b-2507 Done
# google/gemini-2.5-flash-lite Done
# meta-llama/llama-3.3-70b-instruct:free


# deepseek/deepseek-chat-v3.1:free
# mistralai/ministral-8b
# meta-llama/llama-4-maverick:free
# google/gemini-2.5-flash
# qwen/qwen3-235b-a22b-thinking-2507 slow?


# basic classification
# ptype
python ./test.py -t testmodelname -m zero_shot -c mix_5_0 -s 1 -n 100 -p 1 2 3 4 -q mcq tf >> ./log/test_output1.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_5_0_option.json -t option >> ./log/judge_output1.log
# context
# python ./test.py -t testmodelname -m zero_shot -c mix_0_0 -s 1 -n 100 -p 4 -q mcq >> ./log/test_output1.log
# python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_0_0_option.json -t option >> ./log/judge_output1.log
# python ./test.py -t testmodelname -m zero_shot -c mix_10_0 -s 1 -n 100 -p 4 -q mcq >> ./log/test_output1.log
# python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_10_0_option.json -t option >> ./log/judge_output1.log
# python ./test.py -t testmodelname -m zero_shot -c mix_20_0 -s 1 -n 100 -p 4 -q mcq >> ./log/test_output1.log
# python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_20_0_option.json -t option >> ./log/judge_output1.log
# python ./test.py -t testmodelname -m zero_shot -c mix_5_15 -s 1 -n 100 -p 4 -q mcq >> ./log/test_output1.log
# python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_5_15_option.json -t option >> ./log/judge_output1.log
# python ./test.py -t testmodelname -m zero_shot -c mix_5_30 -s 1 -n 100 -p 4 -q mcq tf >> ./log/test_output1.log
# python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_5_30_option.json -t option >> ./log/judge_output1.log

# basic generation
# ptype
python ./test.py -t testmodelname -m zero_shot -c mix_5_0 -s 1 -n 100 -p 1 2 3 4 -q open >> ./log/test_output2.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_5_0_open.json -t open >> ./log/judge_output2.log

# context
python ./test.py -t testmodelname -m zero_shot -c mix_0_0 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_0_0_open.json -t open >> ./log/judge_output2.log
python ./test.py -t testmodelname -m zero_shot -c mix_10_0 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_10_0_open.json -t open >> ./log/judge_output2.log
python ./test.py -t testmodelname -m zero_shot -c mix_20_0 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_20_0_open.json -t open >> ./log/judge_output2.log
python ./test.py -t testmodelname -m zero_shot -c mix_5_15 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_5_15_open.json -t open >> ./log/judge_output2.log
# python ./test.py -t testmodelname -m zero_shot -c mix_5_30 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log
# python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_5_30_open.json -t open >> ./log/judge_output2.log

# method
python ./test.py -t testmodelname -m reminder -c mix_5_15 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_reminder_mix_5_15_open.json -t open >> ./log/judge_output3.log
python ./test.py -t testmodelname -m cot -c mix_5_15 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_cot_mix_5_15_open.json -t open >> ./log/judge_output3.log
python ./test.py -t testmodelname -m rag -c mix_5_15 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_rag_mix_5_15_open.json -t open >> ./log/judge_output3.log

python ./test.py -t testmodelname -m reminder -c mix_5_30 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_reminder_mix_5_30_open.json -t open >> ./log/judge_output3.log
python ./test.py -t testmodelname -m cot -c mix_5_30 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_cot_mix_5_30_open.json -t open >> ./log/judge_output3.log
python ./test.py -t testmodelname -m rag -c mix_5_30 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_rag_mix_5_30_open.json -t open >> ./log/judge_output3.log

# multi preference test
# generalization
python ./test_multi_pref.py -t testmodelname -m zero_shot -c mix_5_0 -s 1 -n 100 -p 4 -q mcq -k Pref_generalized >> ./log/test_output4.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_5_0_Pref_generalized_option.json -t multi_option >> ./log/judge_output4.log
python ./test_multi_pref.py -t testmodelname -m reminder -c mix_5_0 -s 1 -n 100 -p 4 -q mcq -k Pref_generalized >> ./log/test_output4.log
python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_reminder_mix_5_0_Pref_generalized_option.json -t multi_option >> ./log/judge_output4.log
# python ./test_multi_pref.py -t testmodelname -m zero_shot -c blind -s 1 -n 100 -p 4 -q mcq -k Pref_generalized >> ./log/test_output4.log
# python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_blind_Pref_generalized_option.json -t multi_option >> ./log/judge_output4.log
# # multi pref
# python ./test_multi_pref.py -t testmodelname -m zero_shot -c mix_5_0 -s 1 -n 100 -p 4 -q mcq -k Pref_init >> ./log/test_output4.log
# python ./judge.py -m anthropic/claude-sonnet-4 -f test/testmodelname_zero_shot_mix_5_0_Pref_init_option.json -t option >> ./log/judge_output4.log