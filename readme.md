## File Structure

```  
root/
├── data/
│   └── persona_hub.jsonl 	# PersonaHub dataset: the persona pool from which our seed personas are sampling from
│   └── selected_personas.json          # preliminary sampled personas
│
├── template/ 				# template for data generation
│   ├── conversation_template.json      # template for conversation generation
│   ├── cot_qa.json                     # few-shot chain-of-thought examples
│   ├── event_template.json             # template for events generation
│   ├── judge_score_template.json       # template for LLM-as-a-judge outputs
│   ├── preference_template.json        # template for preferences generation
│   ├── profile_template.json           # template for user profile generation
│   └── qa_template.json                # template for preference-query generation
│
└── test_data/				# generated test dataset
│   ├── user/				# user data folder
│   │   └── [uid]/                      # user-specific data of user with [uid]
│   │       ├──data_[uid]_profile.json              # user profile data: demographics, persona, biography, preferences
│   │       ├──data_[uid]_event_conversation.json   # user life-event conversation data
│   │       ├──data_[uid]_pref_conversation.json    # user preference_expression conversation data
│   │       ├──data_[uid]_qa.json                   # user preference-query for original preferences
│   │       └──data_[uid]_qa_infer.json             # user preference-query for generalized preferences
│   │
│   ├── context_history_index.json		# the index of conversation sessions for concatenating into a complete context history
│   ├── profiles.json					# extended user profile for all users in dataset
│   └── random_conversation.json		# random conversation data
│
├── prompts.py 	        # prompts for generation pipeline and LLM-as-a-judge
├── prepare_data.py 	# code for generation pipeline
├── test.py 	        # code for model testing
├── judge.py 	        # code for test result evaluation
├── utils.py 	        # tool function set
├── run_generation.sh   # bash script example for running prepare_data.py
├── run_test.sh         # bash script example for running test.py
├── run_judge.sh        # bash script example for running judge.py
├── readme.md
└── requirements.txt

```

## Using the Benchmark

All the generated user data for testing are stored in ```test_data/```, 

### User Profile

```{uid}/data_{uid}_profile``` stores all the core user information, including demographics, general events, preferences and preference events. It is not served as input in benchmarking, just function as ground truth during data generation extending. 

### Conversation History

You can freely build the user-llm interaction history by organizing the three types of conversations for a user from file: 

- ```random_conversation.json```: random conversation that contain no use profile data, can be used for all users.

- ```{uid}/data_{uid}_event_conversation.json```: general event conversations that is organized by personal life event stages.

  ``````
  {
      "0": {			# life event stage, correspondent to the event list intervals in user profile. 
      				# eg. "0": stage before life event_0, "1": state between event_0 and event_1
          "session_1": [		# conversation sessions
                  {"timestamp": ,"user": ,"assistant": },
                  {"timestamp": ,"user": ,"assistant": }
  		]
  	}
  }
  ``````

  

- ```{uid}/data_{uid}_pref_conversation.json```: user preference indication conversation that is organized by user preference and preference indication type. Format:

  ``````
  {
      "Pref_0": {			# key is the same as preference record in user profile
          "1": {			# preference implication level, 1-4 from explicit to implicit
              "session_1": [		# conversation sessions
                  {"timestamp": ,"user": ,"assistant": },
                  {"timestamp": ,"user": ,"assistant": }
              ]
          }
  	}
  }
  ``````

### Query and Answer

All the query and answer data for a user are stored in ```{uid}/data_{uid}_qa.json```, organized by user preference. Each QA formats like:

``````
{
	"Pref_0": { 		# key is the same as preference record in user profile
        "Preference": 	# preference to test
        "Query": 		# query, serves both as MCQ and open-ended question
        "MCQ_options": {"A": ,"B": ,"C": ,"D": }, # MCQ option for query
        "Correct_Answer": 	# Correct option in MCQ
        "T_Query": 		# True or False question, same query as MCQ and the right option in MCQ.
        "F_Query": 		# True or False question, same query as MCQ and A wrong option in MCQ.
    }
}
``````

### LLM-as-Judge

For evaluating open-ended answer, the initially designed prompts to conduct LLM-as-Judge method is stored in ```prompts.py```, prompts in ```prompts_for_qa_judge()``` is specified for each error type.