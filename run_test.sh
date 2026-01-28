#!/bin/bash

# classification task
python ./test.py -t testmodelname -m zero_shot -c mix_5_0 -s 1 -n 100 -p 4 -q mcq tf >> ./log/test_output1.log

# generation task
# across preference expression
python ./test.py -t testmodelname -m zero_shot -c mix_5_0 -s 1 -n 100 -p 1 2 3 4 -q open >> ./log/test_output2.log

# across context length
python ./test.py -t testmodelname -m zero_shot -c mix_0_0 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log
python ./test.py -t testmodelname -m zero_shot -c mix_10_0 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log
python ./test.py -t testmodelname -m zero_shot -c mix_20_0 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log
python ./test.py -t testmodelname -m zero_shot -c mix_5_15 -s 1 -n 100 -p 4 -q open >> ./log/test_output2.log

# across method
python ./test.py -t testmodelname -m reminder -c mix_5_15 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log
python ./test.py -t testmodelname -m cot -c mix_5_15 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log
python ./test.py -t testmodelname -m rag -c mix_5_15 -s 1 -n 100 -p 4 -q open >> ./log/test_output3.log

# pref generalization
python ./test_multi_pref.py -t meta-llama/llama-3.3-70b-instruct -m zero_shot -c mix_5_0 -s 1 -n 100 -p 4 -q open -k Pref_generalized >> ./log/test_output4.log
python ./test_multi_pref.py -t meta-llama/llama-3.3-70b-instruct -m reminder -c mix_5_0 -s 1 -n 100 -p 4 -q open -k Pref_generalized >> ./log/test_output4.log
