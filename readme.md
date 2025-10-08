## File Structure

```  
work/
├── config.yaml
├── generate_data.ipynb 	# interaction codes for data generation (under testing)
├── model_test.ipynb 		# interaction codes for model test (under testing)
├── prepare_data.py 		# For intergrating data generation codes (in progress) 
├── prompts.py 				# prompts for data curation and llms-as-judge (under testing)
├── readme.md
├── utils.py 				# utils for data generation
├── run.sh 				    # bash script example for running prepare_data.py
│
├── data/
│   └── persona_hub.jsonl 	# PersonaHub: the persona pool from which our seed personas are sampling from
│
├── template/ 				# template for data generation outputs from LLMs
│   ├── conversation_template.json
│   ├── event_template.json
│   ├── judge_template.json
│   ├── preference_template.json
│   ├── profile_template.json
│   └── qa_template.json
│
└── test_data/				# generated test data
    ├── profiles.json					# extended user profile for all users
    ├── random_conversation.json		# random conversation data for all users
    └── 00001/							# file dir named as uid, stores user data for user_{uid}
        ├── data_00001_event_conversation.json		# general event conversation
        ├── data_00001_pref_conversation.json		# preference indication conversation
        ├── data_00001_profile.json					# user profile: demographics, general events, preference and preference event.
        ├── data_00001_qa.json 						# user preference query and answer data
        └── data_00001_qa_answer_judge.json			# trail testing result (not a part of benchmark dataset)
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