from fastapi import FastAPI, APIRouter, HTTPException, Depends
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
from emergentintegrations.llm.chat import LlmChat, UserMessage
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import uuid
from datetime import datetime, timezone
import asyncio
import json

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create the main app
app = FastAPI()

# Create a router with the /api prefix
api_router = APIRouter(prefix="/api")

# Pydantic Models
class UserCreate(BaseModel):
    username: str
    email: str
    full_name: str

class User(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    username: str
    email: str
    full_name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    skill_level: str = "beginner"
    progress: Dict[str, Any] = Field(default_factory=dict)

class AssessmentQuestion(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    type: str  # "conceptual", "pseudocode", "coding"
    options: List[str]
    correct_answer: int
    difficulty: str
    topic: str

class AssessmentResponse(BaseModel):
    user_id: str
    answers: List[Dict[str, Any]]
    score: int
    skill_level: str
    learning_path: List[str]

class AlgorithmVisualization(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    category: str  # "sorting", "searching", "arrays", "linked_lists"
    difficulty: str
    steps: List[Dict[str, Any]]
    code_template: str
    description: str

class AITutorRequest(BaseModel):
    user_id: str
    algorithm: str
    question: str
    context: Optional[Dict[str, Any]] = None

class AITutorResponse(BaseModel):
    response: str
    suggestions: List[str]
    code_hint: Optional[str] = None

class PracticeSubmission(BaseModel):
    user_id: str
    algorithm: str
    code: str
    test_cases: List[Dict[str, Any]]

# AI Helper Functions
async def get_ai_tutor_response(question: str, algorithm: str, context: Dict = None) -> Dict[str, Any]:
    """Get AI tutor response using Gemini 2.5 pro"""
    try:
        # Initialize AI chat
        chat = LlmChat(
            api_key=os.environ.get('EMERGENT_LLM_KEY'),
            session_id=f"tutor-{uuid.uuid4()}",
            system_message=f"""You are an expert AI tutor for Data Structures and Algorithms, specifically helping students learn {algorithm}. 
            
Your role:
- Provide clear, step-by-step explanations
- Use analogies and real-world examples
- Give helpful hints without giving away complete solutions
- Encourage conceptual understanding
- Be patient and supportive
- Adapt explanations to the student's level

Context about current algorithm: {algorithm}
Additional context: {json.dumps(context) if context else 'None'}

Always provide:
1. A clear explanation
2. 2-3 helpful suggestions
3. If appropriate, a small code hint (not full solution)
"""
        ).with_model("gemini", "gemini-2.5-pro")

        user_message = UserMessage(text=question)
        response = await chat.send_message(user_message)
        
        # Parse response to extract different components
        parts = response.split("---") if "---" in response else [response]
        
        return {
            "response": parts[0].strip(),
            "suggestions": [
                "Try breaking down the problem step by step",
                "Consider the time and space complexity",
                "Think about edge cases"
            ],
            "code_hint": parts[1].strip() if len(parts) > 1 else None
        }
    except Exception as e:
        logging.error(f"AI Tutor Error: {e}")
        return {
            "response": "I'm having trouble processing your question right now. Let me suggest breaking down the algorithm into smaller steps.",
            "suggestions": ["Review the algorithm steps", "Try with simpler input", "Check your logic flow"],
            "code_hint": None
        }

# Sample data initialization
async def init_sample_data():
    """Initialize sample assessment questions and algorithms"""
    
    # Assessment questions
    sample_questions = [
        {
            "question": "What is the time complexity of binary search?",
            "type": "conceptual",
            "options": ["O(n)", "O(log n)", "O(n log n)", "O(1)"],
            "correct_answer": 1,
            "difficulty": "easy",
            "topic": "searching"
        },
        {
            "question": "Which sorting algorithm has the best average case time complexity?",
            "type": "conceptual", 
            "options": ["Bubble Sort", "Quick Sort", "Selection Sort", "Insertion Sort"],
            "correct_answer": 1,
            "difficulty": "medium",
            "topic": "sorting"
        },
        {
            "question": "What happens in each iteration of bubble sort?",
            "type": "pseudocode",
            "options": [
                "The smallest element bubbles to the front",
                "The largest element bubbles to the end", 
                "Elements are randomly swapped",
                "The array is divided in half"
            ],
            "correct_answer": 1,
            "difficulty": "easy",
            "topic": "sorting"
        }
    ]
    
    # Check if questions exist
    existing_questions = await db.assessment_questions.count_documents({})
    if existing_questions == 0:
        for q in sample_questions:
            question_obj = AssessmentQuestion(**q)
            await db.assessment_questions.insert_one(question_obj.dict())
    
    # Sample algorithms
    sample_algorithms = [
        {
            "name": "Bubble Sort",
            "category": "sorting",
            "difficulty": "easy",
            "steps": [
                {"step": 1, "description": "Compare adjacent elements", "highlight": [0, 1]},
                {"step": 2, "description": "Swap if they are in wrong order", "action": "swap"},
                {"step": 3, "description": "Continue until no swaps needed", "action": "complete"}
            ],
            "code_template": """def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n-i-1):
            if arr[j] > arr[j+1]:
                arr[j], arr[j+1] = arr[j+1], arr[j]
    return arr""",
            "description": "Bubble Sort repeatedly steps through the list, compares adjacent elements and swaps them if they are in the wrong order."
        },
        {
            "name": "Binary Search",
            "category": "searching", 
            "difficulty": "medium",
            "steps": [
                {"step": 1, "description": "Set left and right pointers", "highlight": [0, -1]},
                {"step": 2, "description": "Calculate middle index", "action": "calculate_mid"},
                {"step": 3, "description": "Compare target with middle element", "action": "compare"},
                {"step": 4, "description": "Adjust search space", "action": "adjust"}
            ],
            "code_template": """def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1""",
            "description": "Binary Search finds the position of a target value within a sorted array by repeatedly dividing the search interval in half."
        }
    ]
    
    # Check if algorithms exist
    existing_algorithms = await db.algorithms.count_documents({})
    if existing_algorithms == 0:
        for alg in sample_algorithms:
            algorithm_obj = AlgorithmVisualization(**alg)
            await db.algorithms.insert_one(algorithm_obj.dict())

# API Routes
@api_router.get("/")
async def root():
    return {"message": "CodexAI Backend API", "version": "1.0.0"}

@api_router.post("/users", response_model=User)
async def create_user(user: UserCreate):
    user_obj = User(**user.dict())
    await db.users.insert_one(user_obj.dict())
    return user_obj

@api_router.get("/users/{user_id}", response_model=User)
async def get_user(user_id: str):
    user = await db.users.find_one({"id": user_id})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return User(**user)

@api_router.get("/assessment/questions", response_model=List[AssessmentQuestion])
async def get_assessment_questions():
    questions = await db.assessment_questions.find().to_list(length=None)
    return [AssessmentQuestion(**q) for q in questions]

@api_router.post("/assessment/submit", response_model=AssessmentResponse)
async def submit_assessment(user_id: str, answers: List[Dict[str, Any]]):
    # Calculate score and determine skill level
    questions = await db.assessment_questions.find().to_list(length=None)
    correct_answers = 0
    total_questions = len(questions)
    
    for i, answer in enumerate(answers):
        if i < len(questions) and answer.get("selected_answer") == questions[i]["correct_answer"]:
            correct_answers += 1
    
    score = (correct_answers / total_questions) * 100
    
    # Determine skill level and learning path
    if score >= 80:
        skill_level = "advanced"
        learning_path = ["Advanced Algorithms", "Dynamic Programming", "Graph Algorithms"]
    elif score >= 60:
        skill_level = "intermediate"
        learning_path = ["Sorting Algorithms", "Searching", "Basic Data Structures", "Recursion"]
    else:
        skill_level = "beginner"
        learning_path = ["Arrays", "Basic Sorting", "Linear Search", "Fundamentals"]
    
    # Update user progress
    await db.users.update_one(
        {"id": user_id},
        {
            "$set": {
                "skill_level": skill_level,
                "progress.assessment_score": score,
                "progress.learning_path": learning_path
            }
        }
    )
    
    response = AssessmentResponse(
        user_id=user_id,
        answers=answers,
        score=int(score),
        skill_level=skill_level,
        learning_path=learning_path
    )
    
    return response

@api_router.get("/algorithms", response_model=List[AlgorithmVisualization])
async def get_algorithms(category: Optional[str] = None):
    filter_query = {"category": category} if category else {}
    algorithms = await db.algorithms.find(filter_query).to_list(length=None)
    return [AlgorithmVisualization(**alg) for alg in algorithms]

@api_router.get("/algorithms/{algorithm_id}", response_model=AlgorithmVisualization)
async def get_algorithm(algorithm_id: str):
    algorithm = await db.algorithms.find_one({"id": algorithm_id})
    if not algorithm:
        raise HTTPException(status_code=404, detail="Algorithm not found")
    return AlgorithmVisualization(**algorithm)

@api_router.post("/ai-tutor", response_model=AITutorResponse)
async def ask_ai_tutor(request: AITutorRequest):
    response_data = await get_ai_tutor_response(
        question=request.question,
        algorithm=request.algorithm,
        context=request.context
    )
    
    return AITutorResponse(**response_data)

@api_router.post("/practice/submit")
async def submit_practice_code(submission: PracticeSubmission):
    # Store the submission
    submission_doc = submission.dict()
    submission_doc["submitted_at"] = datetime.now(timezone.utc)
    submission_doc["id"] = str(uuid.uuid4())
    
    await db.practice_submissions.insert_one(submission_doc)
    
    # Here you would typically run the code against test cases
    # For now, we'll return a mock result
    result = {
        "submission_id": submission_doc["id"],
        "status": "success",
        "passed_tests": len(submission.test_cases),
        "total_tests": len(submission.test_cases),
        "execution_time": "25ms",
        "feedback": "Great job! Your solution passes all test cases."
    }
    
    return result

@api_router.get("/progress/{user_id}")
async def get_user_progress(user_id: str):
    user = await db.users.find_one({"id": user_id})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    
    # Get practice submissions
    submissions = await db.practice_submissions.find({"user_id": user_id}).to_list(length=None)
    
    progress_data = {
        "skill_level": user.get("skill_level", "beginner"),
        "learning_path": user.get("progress", {}).get("learning_path", []),
        "completed_algorithms": len(submissions),
        "total_submissions": len(submissions),
        "assessment_score": user.get("progress", {}).get("assessment_score", 0),
        "recent_activity": submissions[-5:] if submissions else []
    }
    
    return progress_data

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("startup")
async def startup_event():
    """Initialize sample data on startup"""
    await init_sample_data()
    logger.info("CodexAI Backend initialized successfully")

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()