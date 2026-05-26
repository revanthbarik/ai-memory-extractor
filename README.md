# AI Memory Extractor
# AI Memory Extractor

An AI-powered memory extraction system that converts unstructured meeting notes into structured and searchable memory.

The project extracts key points, action items, decisions, priorities, and important context from raw notes using LLMs and allows the user to retrieve useful information later instead of manually searching through long notes.

---

## Why I Built This

During meetings and project discussions, important information often gets lost inside long notes or chats. It becomes difficult to remember:

- What decisions were made
- Who was assigned which task
- What deadlines were discussed
- Which context matters later

I built this project to understand how AI systems can extract useful memory from raw text and make that information reusable later.

---

## The Problem

Most meeting notes are unstructured and difficult to search.

For example, a note may contain multiple people, tasks, priorities, and deadlines mixed together in plain text. Reading old notes repeatedly wastes time and important details can be missed.

This project solves that by converting raw notes into structured memory that can later be retrieved and reused.

---

## video demo:
https://drive.google.com/file/d/18YXF6YWswjjEPttyX79pZj46Xbaue_-n/view?usp=sharing


## Features

- Extracts structured memory from raw meeting notes
- Identifies key points and action items
- Detects responsible people and deadlines
- Stores extracted memory locally
- Retrieves relevant past context
- Uses LLMs for intelligent memory extraction
- Simple Streamlit-based user interface

---

## Tech Stack

- Python
- Streamlit
- OpenAI API
- Vector Search / Semantic Retrieval
- Local Storage
- Prompt Engineering

---

## How It Works

1. The user enters meeting notes or project notes.
2. The notes are sent to the LLM for structured extraction.
3. The system extracts:
   - Key points
   - Action items
   - Decisions
   - Priorities
   - Important context
4. The extracted memory is stored locally.
5. When the user searches later, relevant memories are retrieved and displayed.

---

## Project Flow

```text
Meeting Notes / Raw Input
        ↓
LLM-based Extraction
        ↓
Structured Memory Output
        ↓
Local Storage
        ↓
Search / Retrieval
        ↓
Relevant Saved Memory

#Example Input 
Manasvi is responsible for onboarding wireframes due by Friday.
Revanth will fix the API parsing issue.
Priority is high due to an upcoming demo next week.

#Example Output 
{
  "key_points": [
    "Onboarding wireframes are due by Friday",
    "API parsing issue needs to be fixed",
    "Priority is high because of an upcoming demo"
  ],
  "action_items": [
    {
      "owner": "Manasvi",
      "task": "Complete onboarding wireframes",
      "deadline": "Friday"
    },
    {
      "owner": "Revanth",
      "task": "Fix the API parsing issue",
      "deadline": null
    }
  ],
  "priority": "High"
}

#Instructions to run the project:

1.Clone the repository:
git clone https://github.com/YOUR_USERNAME/ai-memory-extractor.git
cd ai-memory-extractor

2.Create a virtual environment:
python -m venv venv

3.Activate the virtual environment:
macos/linux: source venv/bin/activate
windows:venv\Scripts\activate

4.Install dependencies:
pip install -r requirements.txt

5. Create .env file and add API keys:
Example: OPENAI_API_KEY=your_api_key_here

6. Run the Streamlit app:
streamlit run app.py



What I Learned
While building this project, I learned:
How LLMs can convert unstructured text into structured information
How prompt engineering affects extraction quality
How semantic retrieval works for memory systems
How to build interactive AI applications using Streamlit
How local storage and retrieval can improve AI workflows
Why structured AI output is important in real applications

Future Improvements
Improve retrieval quality
Add better memory filtering
Add support for uploading files or transcripts
Improve the Streamlit UI
Add memory tagging and categorization
Add deployment support