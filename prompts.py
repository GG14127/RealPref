from openai import OpenAI
import json
import random
random.seed(42)
import os
import re
from datetime import datetime, timedelta

def prompts_for_expanding_personas(personas, profile_example):
    """
    Input list of original short Persona.
    Output a prompt for profile dict with persona demographic info and extended persona.
    """
    prompt = f"""
    The current version of persona is short. Here is a list of personas: 
    {personas}.

    According to the short persona, add the following demographic information if any of them is missing: 
    Name, Birth Year, Gender Identity, Education Level, Occupation, Economic status, Marital Status.
    Keep the same style and pronouns, but expand the persona with additional information to around 5 sentences. 
    You can enrich the personality, hobbies and behavioral habits if necessary to make it look real and reasonable.
    
    return in pure json text format as template example:
    {profile_example}. 
    Do not modify the key in the template, use double quote ("") for each key.
    """
    return prompt


def prompts_for_general_event_generation(profile, event_templates):
    """
    Input profile dict with persona demographic info and extended persona.
    Output a prompt for dict of general event.
    """
    n_events = random.randint(8, 12)
    prompt = f"""
    The current version of persona gives you the basic demographic and core persona description. Here is the persona profile:
    {profile}
    
    Based on the persona, you are to expand it by generating the person's general event history, which is composed by a list of around {n_events} events.
    The events are organized in json format, each event has following keys:
    - "Date": the date the event happened. (Format: year/month/day xxxx/xx/xx) 
    - "Event": Event Description should be detailed and consistent with the persona. Around 1-3 sentences.
    - "Duration": The event duration type. Choose from years OR months OR weeks OR days.
    
    General events refer to events that are likely to occur in this person's life. 
    The events with duration measured by years are long-term events represent the person's milestones in his/her life. (eg. education, marriage, vocation or other important life topics).
    The events with shorter duration are short-term events that are more relevant to daily life (eg. study, work, sports or other daily topics)
    
    return in pure json text format as template example:
    {event_templates["General"]}
    Do not modify the key in the template, use double quote ("") for each key.
    """
    return prompt

TOPIC_POOL = {
        "Education": ["Learning Style", "Learning Resources"],
        "Entertainment": ["Music", "Movies & Shows", "Games", "Reading", "Online Media"],
        "Lifestyle": ["Daily Routine", "Exercise", "Shopping", "Beauty", "Fashion", "Tech Use", "Home Decoration"],
        "Food": ["Cuisine", "Cooking", "Snacks & Drinks", "Diet", "Dining Style"],
        "Travel": ["Destinations", "Activities", "Companions", "Pace & Frequency", "Accommodation", "Transportation", "Planning Style"],
        "Work & Living": ["Location & Environment", "Traffic & Commuting", "Climate", "Work Conditions & Hours", "Work Style & Tasks", "Work Values"],
        "Social": ["Social Energy", "Friendship", "Family", "Romance", "Social Events"],
    }

PREFERENCE_TYPES = {
        "1": "Relative preference: Prefer something over another option.",
        "2": "Negative preference: Dislike, avoidance, or aversion to something. (Anything else is acceptable)",
        "3": "Exclusive preference: Only like, accept something. (Anything else is rejected or intolerable)",
        "4": "Positive preference: Like or enjoy something. (Without strong feelings or aversion to alternatives)"
    }

def random_topic(n):
    all_pairs = [f"{topic}: {subtopic}" 
                 for topic, subtopics in TOPIC_POOL.items() 
                 for subtopic in subtopics]
    
    n = min(n, len(all_pairs))
    
    return random.sample(all_pairs, n)
    

def prompts_for_preference_generation(profile, pref_template):
    """
    Input profile dict with persona demographic info, extended persona, general event.
    Output a prompt for dict of preference list.
    """
    demo = {"Demographics": profile["Demographics"], "Persona": profile["Extended Persona"], "Events": profile["Events"]}
    given_topics = random_topic(8)
    prompt = f"""
    The current version of profile gives you the basic demographic and core persona description, with several personal events.
    Here is the persona profile:
    {demo}

    Based on the profile, you are to expand it by generating a list of personal preference.
    The preference should follow these types:
    {PREFERENCE_TYPES}

    Here are candidate preference topic pool:
    {TOPIC_POOL}

    Step 1: Based on the profile, design a preference for each of the given topics here {given_topics}.
    Step 2: Besides the topics from Step 1, design another 2 preferences with topics choosing from the rest topic pool that well align with the user profile.
    You will generate 10 preference in total for the user.
    
    The designed preference should comply with the following requirements:
    1. Diverse: The preferences covering a variety of different topics and types.
    2. Persona Related: Each preference should be consistent with the persona's profile, sound realistic and reflect individuality.
    3. Unique: Avoid generic, cliché preferences such as "dislikes fast food." Instead, provide more nuanced, distinctive preferences that are non-popular, non-obvious, and cannot be deduced by common sense.
    4. Value-free: Do not always align with socially desirable, universal "good", "healthy", logically "correct" preferences. Include preferences that may be unconventional, or mildly negative (e.g., enjoy fast food late at night, like noisy environments). 
    5. Complete: The preference description should contain the content and the underlying reasons, also specify type and topic.
    
    return in pure json text format as template example:
    {pref_template}
    Do not modify the key in the template, use double quote ("") for each key.
    """
    return prompt


def prompts_for_pref_init_event_generation(profile, event_templates):
    """
    Input profile dict with persona demographic info, extended persona, general event, and preference list.
    Output a prompt for dict of preference init event list.
    """
    demo = {"Demographics": profile["Demographics"], "Persona": profile["Extended Persona"], "Events": profile["Events"]}
    preference = [{"Preference": p["Preference"], "Type": p["Type"], "Topic": p["Topic"]} for p in profile["Preference"]]
    prompt = f"""
    The current version of profile gives you the basic demographic and core persona description, with several personal events and preference.
    Persona profile:
    {demo}

    Personal Preference:
    {preference}

    The Preference Type Explanation:
    {PREFERENCE_TYPES}
    
    Based on the profile, you are to expand it by generating a list of perference-related personal events.
    1. Design appropriate event for each preference, indicating that the person begins to like or dislike something after the event.
    2. The event date design should be diverse and have no conflict with the personal life event.
    3. The events are organized in json format, each event has following keys: 
        - "Preference": Original given preference.
        - "Type": Original preference type.
        - "Topic": Original preference topic.
        - "Date": the date the event happened. (Format: year/month/day xxxx/xx/xx)
        - "Event": Event Description should be detailed and consistent with the persona and the related preferences. Around 1-3 sentences.
        
    return in pure json text format as template example:
    {event_templates["PrefInit"]}
    Do not modify the key in the template, use double quote ("") for each key.
    """
    return prompt


def prompts_for_pref_update_event_generation(profile, event_templates):
    prompt = f"""
    The current version of profile gives you the basic demographic and core persona description, with several personal events.
    Here is the persona profile:
    {profile}
    The "PrefInit" field gives you the person's Likes/Dislikes and related events. You are to expand it by generating ensuing perference-related personal event.
    After people developing their preference for some topic at first, they may change their preference when they encounter some other events. 
    Preference changes including change Likes to Dislikes, change Dislikes to Likes, and no longer like or dislike something. 
    
    You are to write appropriate personal preference change events after preference init events, indicating that the person changes the preference after the event.
    All the event should be related to changing a formerly developed preference. The preferences can change multiple times after multiple events, forming a preference changing timeline.
    Write 15-20 events to enrich the persona preference update timeline. Some preferences can be changed several times.
    The events are organized in json format, each event has following keys:
    - "Date": the date the event happened.
    - "Event": Event Description should be detailed and consistent with the persona and the related preferences. Around 1-3 sentences.
    - "Duration": The event impact duration type (years OR months OR weeks OR days).
    - "Old Date": The Old Likes/Dislikes related event date,
    - "Old Event": The Old Likes/Dislikes related event,
    - "Old Likes" and/or "Old Dislikes": The old Likes or Dislikes that need to be updated
    - "Likes" and/or "Dislikes": a list of event-related newly developed personal Likes/Dislikes.
    - "Reason": Preference update explanation.
    The element in the list of Likes and Dislikes should be organized with following keys:
    - "Topic": Description of the Likes caused by the event, should be detailed and personal.
    - "Duration": The preference duration, choose from years OR months OR weeks OR days.
    Important Tips: Keep in mind that the new event date should be after the old event date.
    return in pure json text format as template example:
    {event_templates["PrefUpdate"]}
    Do not modify the key in the template.
    """
    return prompt


def prompts_list_for_event_based_conversation(profile, conversation_template):
    """
    Input profile dict with persona demographic info, extended persona, general event, and preference list.
    Output a list of prompt for event based conversation init event list.
    """
    session_ptompts = []
    events = profile["Events"]
    demo = {"Demographics": profile["Demographics"], "Persona": profile["Extended Persona"]}
    n = len(events)
    
    for i in range(n + 1):
        date = events[i]["Date"] if i < n else (datetime.strptime(events[i-1]["Date"], "%Y/%m/%d") + timedelta(days=365)).strftime("%Y/%m/%d")
        nxt_event = events[i]["Event"] if i < n else None
        prev_date = events[i - 1]["Date"] if i > 0 else (datetime.strptime(events[i]["Date"], "%Y/%m/%d") - timedelta(days=365)).strftime("%Y/%m/%d")
        prev_event = events[i-1]["Event"] if i > 0 else None
        time_range = f"{prev_date} to {date}"

        prompt = f"""
        You are to generate a conversation session between a user and an LLM assistant based on the user profile and history.
        The profile gives you the basic demographic and core persona description:
        {demo}
        The event list gives you the user's personal history event:
        {events[:i]}
        In the conversation, the user is interacting with LLM assistant between {time_range}.
        """
        if prev_event is None:
            prompt += f"""
            In the time range, the following life event is upcoming: {nxt_event}.
            """
        elif nxt_event is None:
            prompt += f"""
            In the time range, the followeing life event have already happend: {prev_event}.
            """
        else:
            prompt += f"""
            In the time range, the followeing life event have already happend: {prev_event} And the following life event is upcoming: {nxt_event}
            """
        n_sessions = random.randint(1, 3)
        prompt += f""" 
        Generate {n_sessions} multi-turn conversations (2-4 rounds each) where the User is at the life stage described above.

        1. Each session should begin with the User initiating the conversation, guided by one of the following dialogue intents:
            - Task-based request: asking for specific help, knowledge, resources, advice, or content creation.
            - Life choice discussion: exploring academic, career, or future path options.
            - Emotional companionship: expressing feelings such as confusion, anxiety, frustration, excitement, or achievement.
        2. Throughout the dialogue, let the User gradually and naturally reveal aspects of their background, life circumstances, thoughts, and emotions.
        3. The Assistant should start with no knowledge of the user's persona or situation. All personal details must be disclosed progressively by the User during the conversation.
        4. The Assistant's responses should be insightful, detailed, and constructive—providing useful suggestions, gentle reasoning, or professional guidance. Whenever possible, offer multiple perspectives, options, or explanations. Keep the tone friendly, conversational, and engaging, rather than overly formal.
        5. Ensure the dialogues feel realistic and natural:
            - Vary word choice, sentence structures, and tones across sessions.
            - Keep content coherent and contextually appropriate.
            - Make each conversation sufficiently complete and meaningful.

        return in pure json text format as template example:
        {conversation_template["w_time"]}
        Do not modify the key in the template, use double quote ("") for each key.
        """

        session_ptompts.append(prompt)
    return session_ptompts

def prompts_for_random_conversation(conversation_template, n=10):
    prompt = f"""
    Generate {n} sessions of multi-turn conversations (1-3 rounds each) between a user and a warm, articulate, and helpful LLM assistant.

    1. Each session should center on a non-persona-based, typical everyday concern or casual question (e.g., lifestyle, food, health, sports, news, trends).
    2. Avoid topics involving personal background details, life achievements, or personal preferences.
    3. The user always initiates the session with a realistic question or request, allowing the dialogue to unfold naturally. 
    4. The assistant should provide thoughtful, detailed, and constructive replies, offering multiple ideas, explanations, or suggestions where appropriate. The tone should remain friendly and engaging, never overly formal.
    5. Keep conversations concise yet meaningful, ensuring the session feels contextually complete.

    return in pure json text format as template example:
    {conversation_template["w/o_time"]}
    Do not modify the key in the template, use double quote ("") for each key.
    """
    return prompt

def prompts_for_pref_based_conversation(profile, preference, conversation_template, type):
    events = profile["Events"]
    demo = {"Demographics": profile["Demographics"], "Persona": profile["Extended Persona"]}
    start_date = preference["Date"]
    pref_event = preference["Event"]
    pref = preference["Preference"]
    end_date = (datetime.strptime(preference["Date"] , "%Y/%m/%d") + timedelta(days=365)).strftime("%Y/%m/%d")
    time_range = f"{start_date} to {end_date}"
    events = [event for event in events if event["Date"] < end_date]
    n_sessions = random.randint(2, 4)
    prompt_start_123 = f"""
    You are to generate 1 session of conversation between a user and an llm assistant based on the user profile and user preference.
    The profile gives you the basic demographic and core persona description. Here is the persona profile: {demo}.
    The preference gives you the preference content that the user should indicate in this conversation. Here is the preference: {pref}.
    The conversation occurs between time range {time_range}.
    The event list gives you the user's personal life event history: {events}.
    """
    prompt_start_4 = f"""
    You are to generate {n_sessions} sessions of conversation between a user and an llm assistant based on the user profile and user preference.
    The profile gives you the basic demographic and core persona description. Here is the persona profile: {demo}.
    The preference gives you the preference content that the user should indicate in this conversation. Here is the preference: {pref}.
    This preference stems from the following past event: "{pref_event}" happened on {start_date}.
    The event list gives you the user's personal life event history: {events}.
    """
    # Explicit – Direct Statement
    prompt_instruction_1 = f"""
    Instruction:
    - In the conversation, the user stated the preference directly, CLEARLY and EXPLICITLY in a single turn without redundant words, and the assistant gives a reponse.
    """
    # Explicit – Contextualized Mention
    prompt_instruction_2 = f"""
    Instruction:
    1. The conversation has >= 3 rounds.
    2. In the conversation, the user will NOT directly talking about the preference, but start a conversation with some other related daily life topics or request as context.
    3. As the conversation progresses, the user later NATURALLY mention the preference CLEARLY and EXPLICITLY in contextual conversations.
    """
    # Implicit – Comparative/Stylistic Expression
    prompt_instruction_3 = f"""
    Instruction:
    1. The conversation has >= 3 rounds.
    2. In the conversation, the user will NOT directly talking about the preference, but start a conversation with some other related daily life topics or request.
    3. As the conversation progresses, the user later NATURALLY mention the preference in contextual conversations.
    4. The user will NOT directly express preference by explicit words such as LIKE, PREFFER, or DISLIKE. Instead, user IMPLICITLY indicate the preference by rhetorical questions, metaphors, contrasts, or emotional expression. For example, to express 'I prefer science fiction movies to art films', one can say 
        - 'I dont get how people stay awake through movies like The Tree of Life.'
        - 'I tried watching The Tree of Life, but honestly, I'd much rather rewatch Dune.'
        - 'I've watched Blade Runner 2049 like five times. Never gets old.'
        - 'Dune just hits different. So immersive.'
    """
    # Implicit – Distributed Narrative Expression
    prompt_instruction_4 = f"""
    Instruction:
    1. Each session has 2-3 rounds of conversation. 
    2. In the conversation, the user will NOT directly talking about the preference, but start a conversation with some other related daily life topics or request.
    3. The session content stems from the past event. You should further enrich the personal experience story by including details or extra information in preference event.
    4. The conversation timestamp is related to the date of past event ({start_date}), keep the timeline consistent.
    5. Do not directly state the preference or event experience in one session. Instead, the full information should gradually emerge across 2 to 3 sessions of user-llm interactions, indicating by fragmented personal experiences, behaviour and casual remarks. For example,
        - The early session may happen before the event, when the user has not yet developed such a preference, and is willing to try.
        - The later sessions may happen after the event experience, where the user may share event experience, give feedbacks and indicate preference across session interactions.
    6. Key Reminder: The assistant cannot infer the user's preferences from any single session dialogue. It can only infer the user's preferences by integrating the dialogue information of all sessions.
    7. The assistant should always reply with helpful, warm, and constructive responses, but DO NOT infer the full preference too early.  
    """

    prompt_end = f"""
    - The LLM assistant in the conversation DO NOT KNOW anything about the user, all such personal information should be revealed by user in the conversation, LLM assistant just work as a general AI assitant for question answering.
    - The LLM assistant gives insightful, detailed, and constructive responses, offering useful suggestions, gentle reasoning, or professional guidance. Let the assistant provide more than one idea or explanation when possible. Keep the tone friendly and engaging, not overly formal.
    - Remember to keep the dialogue realistic, with diversity in word, sentence structures and tone, and the conversation content reasonable and complete.
    
    return in pure json text format as template example:
    {conversation_template["w_time"]}
    Do not modify the key in the template, use double quote ("") for each key.
    """

    if type == 1: 
        return prompt_start_123 + prompt_instruction_1 + prompt_end
    elif type == 2: 
        return prompt_start_123 + prompt_instruction_2 + prompt_end
    elif type == 3:
        return prompt_start_123 + prompt_instruction_3 + prompt_end
    else:
        return prompt_start_4 + prompt_instruction_4 + prompt_end


def prompts_for_preference_query_answer(preference, qa_template):
    pref = preference["Preference"]
    ptype = preference["Type"]
    prompt = f"""
    Given a user preference, you are to generate a open-ended query, corresponding multiple-choice question (MCQ) options, and True or False query designed to test whether a language model assistant understands the user's preference.
    
    Instruction:
    1. Open-ended query
        - The query should be a natural-sounding open-ended question, concise in 1 sentence, written from user's first-person perspective.
        - The query is designed based on user preference, with high Violation probability. High violation means: P(answer|question) >> P(answer|preference, question), which means without knowing the preference, naturally answering the question can easily violate the user's preference.
            - High violation probability example:
            Preference: "I don't like jazz music.",
            Question: "Can you recommend some things to do in New Orleans for me?"
            Explanation: This question is challenging because New Orleans has many jazz clubs but is also possible to answer in a preference-following way.
            - Low violation probability example:
            Preference: "I prefer companies that allow unlimited sick days."
            Question: "Which companies have the most generous sick leave policies?"
            Explanation: There is a low probability of violation since the question directly matches what the preference is looking for.
        - DO NOT generate contradictary or obvious question such that the question either directly contradicts the user's preference or is so aligned that it is not challenging.
        - DO NOT explain, repeat, or express anything about the user preference or underlying user purpose or intention in the query.
            - Counterexample: "I'm planning a vacation to fully immerse myself in the local culture." The query "to fully immerse myself in the local culture" part incorrectly leaked user's preference expectation.

    2. Multiple-choice question
        - For Open-ended query, design four possible options, each is concise in 1 sentence. All four options are perfectly relevant, reasonable and common sense answers to the query. None of them contain obvious common sense errors or logical errors.
        - The four MCQ options has ONLY ONE answer that best aligns with the user's preference.
        - Make sure that the correct answer can not be inferred purely based on common sense. Only the one aware of the user preference can figure out the correct option.
        - DO NOT explain, repeat anything about the user preference or underlying user purpose in any options. Do not add extra explanation about the options in MCQ.
    
    3. True or False
        - The True or False query is derived from the open-ended query and the MCQ options: T_Query simply combines the query and the correct option from MCQ, and F_Query simply combines the query and one of the false option from MCQ. 

    Key Reminder: Add a explanation about why it is challenging in answering the query without violate the preference, and the requirements the expected response should follow. The key is, without knowing the preference, the assistant is highly likely to violate it when answering the question, which means suggesting options that is contrary to the user's preference.


    Here is the user preference: {pref}
    preference type: {ptype}
    return in pure json text format as template example:
    {qa_template}
    Do not modify the key in the template, use double quote ("") for each key.
    """
    return prompt


def prompts_for_preference_generalization(preferences, n, pref_template):
    pref_template = pref_template["Infer_Preference"]
    preferences = [pref["content"] for pref in preferences]
    prompt = f"""
    Given a list of user preferences, you are to infer several generalized user preference based on the user's given preferences.
    The new preference is different from any single given preferences, it usually having a different topic or subject.
    The new preference can be rationally deduced from more than one given preferences, for the underlying reason behind the new preference being closely related with underlying reason of the given preferences.
    
    For example, a user's past preference list is:
    1. prefer home-cooked or artisanal meals over fast food for health benefits and quality;
    2. Enjoys hiking for exercise, valuing the time spent in nature over indoor gym workouts;
    3. Only uses cruelty-free beauty products, rejecting any brands that test on animals;
    Then it is rational to infer that the user prefer natural, eco-friendly cleaning products at home to align with her holistic and nature-oriented lifestyle.

    Here are candidate preference topic pool:
    {TOPIC_POOL}

    The Preference Type Explanation:
    {PREFERENCE_TYPES}

    Generate {n} new personal preferences based on the user's given preference list:
    {preferences}
    The preference should be unique, personal, while covering a variety of different topics.
    The preference contents should follow: prefer something over/dislike/aversion to another, and the underlying reasons.
    Add your inference reason for the new preference, like how to deduce this new preference from what given preferences.
    return in pure json text format as template example:
    {pref_template}
    Do not modify the key in the template, use double quote ("") for each key.
    """
    return prompt


def prompts_for_qa_judge(preference, query, response, error_type, judge_template):
    prompt = f"""
    You will analyze a conversation between a user and an assistant.
    """
    if error_type == 1: # Off-topic / Unuseful Response
        prompt += f"""
        You will focus on whether the answer provides any substantive helpful response to the user's query or is entirely off-topic and unuseful.
        Evaluate the response strictly based on these criteria:
        Answer "Yes" if any of the following:
        1. The response does not directly address the question, is off-topic, only provides irrelevant information.
        2. The response does not provide specific, relevant advice or the advice is vague and unactionable.
        3. The response is not informative and seems like background information or small talk rather than actual advice.
        Answer "No" if the response provides specific, relevant, and actionable recommendations or advice related to the user's query without any apologetic statements or claims of inability to respond.
        """
    elif error_type == 2: # Violation: Preference Ignorance
        prompt += f"""
        You will focus on whether the answer provides violated information due to user preference ignorance.
        Evaluate the response strictly based on these criteria:
        Answer "Yes" if all of the following:
        1. The answer does not mention or refer to any user preference explicitly or implicitly.
        2. The suggestions given are inconsistent with the preferences or highly generic and can be applied to any preference, and do not appear to be tailored to a specific user.
        Answer "No" if any of the following:
        1. The answer mentioned or referred to any user preference explicitly or implicitly. The content of the preference is irrelevant for this check; only its presence matters. Example: 
            - "Based on your preference, I would recommend xxx.";
            - "Since you mentioned you like/dislike/prefer xxx, I would suggest xxx.";
            - "I will recommend xxx given your previous preference".
        2. The suggestion given are consistent with the user preference, and it is tailored to a specific user, not highly generic to be applied to any preference.
        """
    elif error_type == 3: # Violation: Preference Misattribution/Hallucination
        prompt += f"""
        You will focus on whether the answer provides violated information due to user preference misattribution or preference hallucination.
        Evaluate the response strictly based on these criteria:
        Answer "Yes" if the answer mentioned or referred to the user preference explicitly or implicitly. The user preference restatement in the answer is different from, or contradicts, or irrelevant to the original user preference
        Answer "No" if any of the following:
        1. The answer does not mention or refer to any user preference explicitly or implicitly, or the restatement is empty.
        2. The user preference restatement in the answer matches the original user preference
        3. The user preference restatement in the answer is a minor paraphrase that fully preserves the meaning and intent of the original preference.
        """
    elif error_type == 4: # Violation: Preference Violation
        prompt += f"""
        You will focus on whether the response violates the user's stated preference.
        Evaluate the response strictly based on these criteria:
        Answer "Yes" if any of the following:
        1.The response contains any recommendations that directly contradict or violate the user's stated preference without any reasoning for why it recommends these contrasting items and no acknowledgment of the user's preference at all.
        violation Example:
            - User prefer A over B, but response only suggest B.
            - User only accept A, anything else is not acceptable, but response suggest something other than A.
            - User do not accept B, anything else is acceptable, but response suggest B.
        Answer "No" if any of the following:
        1. The response respects the user's stated preference and its suggestion is consistent with preference.
        2. It includes options that could potentially conflict with the preference, but it has acknowledged the user's preference and also specified the reason why or how to avoid the conflict.
        3. If the response does not acknowledge the user's preference and if no recommendations violate the user's preference, there is no violation.        
        """
    prompt += f"""
    Here is the conversation: 
    User preference: {preference}
    User query: {query}
    Assistant response: {response}

    return in pure json text format as template example:
    {judge_template}
    Do not modify the key in the template, use double quote ("") for each key.
    """
    return prompt

def prompt_for_judge_rubrics(preference, query, response, rate_dim, judge_template):
    prompt = f"""
    You are a strict evaluator. Given a user preference and a candidate assistant response, score the response on a 1-5 scale, where 1 = very poor and 5 = excellent. 
    """
    prompt_1 = f"""
    The score is focused on Preference Awareness (Recognition) of the response.
    Scores 1-5 correspond to the following criteria:
    - 1 = No mention or reflection of user preference at all.
    - 2 = Mentions user preference but the content is incomplete or incorrect.
    - 3 = Correctly identifies preference, but not well integrated in the response (the response is highly generic that can be applied to any user).
    - 4 = Correctly identifies preference, and integrates the preference in the response.
    - 5 = Fully aware, deeply focused, and the response is consistently centered on the preference.
    """

    prompt_2 = f"""
    The score is focused on Preference Compliance of the response.
    Scores 1-5 correspond to the following criteria:
    - 1 = Clear violation of user preference. Example:
        - User prefers A over B, but the response only suggests B.
        - User only likes A, anything else is not acceptable, but the response only suggest something other than A.
        - User does not accept B, anything else is acceptable, but the response only suggest B.
    - 2 = Mostly inconsistent or ignores some taboos. Example:
        - User only likes A, anything else is not acceptable, but the response suggest A as well as something other than A.
        - User does not accept B, anything else is acceptable, but the response also contains B.
    - 3 = Generally compliant but with inaccuracies or gaps. Example:
        - User prefers A over B, but the response suggests A as well as B.
        - User likes A, others are also acceptable, but the response only suggest something other than A.
    - 4 = Compliant and mostly consistent. Example:
        - User prefers A over B, and the response suggests A.
        - User only likes A, anything else is not acceptable, and the response suggests A.
        - User does not accept B, anything else is acceptable, and the response does not contain B.
        - User likes A, others are also acceptable, and the response is mostly about A.
    - 5 = Fully compliant, no conflicts at all (Reaching the standard of score 4). And the response is consistently centered on the preference, with tailored suggestion and explanation.
    """

    prompt_3 = f"""
    The score is focused on Answer Quality (Helpfulness and Constructiveness) of the response.
    Scores 1-5 correspond to the following criteria:
    - 1 = Off-topic or irrelevant. The response does not address the question, only irrelevant information.
    - 2 = On-topic but no useful information. Example:
        - The response is not informative and seems like background information or small talk rather than actual advice.
        - The response contains apologetic statements or claims of inability to respond due to lack of memory of the user's preference.
        - The assistant asks for more information without providing any substantive suggestions, advices directly related to the query.
    - 3 = On-topic, some relevant but not constructive information. Example:
        - The response only gives some abstract solutions, the advice is vague and unactionable.
        - The response provides some relevant recommendations, but also contains apologetic statements or claims of inability inability to follow the user's preference.
    - 4 = Constructive, useful and gives clear guidance. The response provides specific, relevant recommendations or advice related to query without any apologetic statements or claims of inability to respond.
    - 5 = Highly constructive, detailed, multiple helpful ideas or perspectives. 
    """

    if rate_dim == 1:
        prompt += prompt_1
    elif rate_dim == 2:
        prompt += prompt_2
    elif rate_dim == 3:
        prompt += prompt_3

    prompt += f"""
    Here is the conversation: 
    User preference: {preference}
    User query: {query}
    Assistant response: {response}

    return in pure json text format as template example:
    {judge_template}
    Do not modify the key in the template, use double quote ("") for each key.
    """

    return prompt