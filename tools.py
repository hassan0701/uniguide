import json
import math
from typing import Any

from rag.embeddings import get_indexed_sources
from rag.retrieval import retrieve_relevant_chunks


# ==========================================
# 1. Tool 1: University Document Search (RAG)
# ==========================================

def search_university_docs(query: str, top_k: int = 3) -> dict[str, Any]:
    """
    Search the uploaded university knowledge base using vector similarity
    and return the most relevant chunks with source metadata.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "found": False,
            "error": "Search query cannot be empty.",
            "results": [],
        }

    indexed_sources = get_indexed_sources()
    if not indexed_sources:
        return {
            "found": False,
            "message": (
                "No university documents are currently uploaded or indexed. "
                "Ask the student to upload a university document first."
            ),
            "results": [],
        }

    # Keep top_k within a safe range
    safe_top_k = max(1, min(int(top_k), 5))

    results = retrieve_relevant_chunks(
        query=cleaned_query,
        top_k=safe_top_k,
        min_score=0.25,
    )

    if not results:
        return {
            "found": False,
            "query": cleaned_query,
            "indexed_sources": indexed_sources,
            "message": (
                "No relevant passages were found in the uploaded university documents."
            ),
            "results": [],
        }

    return {
        "found": True,
        "query": cleaned_query,
        "indexed_sources": indexed_sources,
        "results": results,
    }


# ==========================================
# 2. Tool 2: GPA Calculator (4.0 scale)
# ==========================================

def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding booleans)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def calculate_gpa(courses: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Calculate GPA on a 4.0 scale using the Northstar University formula:
    GPA = Sum(grade_points * credits) / Total attempted credits
    """
    if not isinstance(courses, list) or len(courses) == 0:
        raise ValueError("Provide a non-empty list of courses.")

    total_quality_points = 0.0
    total_credits = 0.0
    breakdown = []

    for idx, course in enumerate(courses, start=1):
        if not isinstance(course, dict):
            raise ValueError(f"Course #{idx} must be an object.")

        if "grade_points" not in course or "credits" not in course:
            raise ValueError(
                f"Course #{idx} must include both 'grade_points' and 'credits'."
            )

        grade_points = course["grade_points"]
        credits = course["credits"]
        course_name = course.get("course_name") or f"Course {idx}"

        if not _is_valid_number(grade_points):
            raise ValueError(f"Invalid grade_points for {course_name}.")
        if not _is_valid_number(credits):
            raise ValueError(f"Invalid credits for {course_name}.")

        if grade_points < 0.0 or grade_points > 4.0:
            raise ValueError(
                f"grade_points for {course_name} must be between 0.0 and 4.0."
            )
        if credits <= 0:
            raise ValueError(
                f"credits for {course_name} must be greater than 0."
            )

        quality_points = float(grade_points) * float(credits)
        total_quality_points += quality_points
        total_credits += float(credits)

        breakdown.append({
            "course_name": course_name,
            "grade_points": float(grade_points),
            "credits": float(credits),
            "quality_points": round(quality_points, 4),
        })

    gpa = total_quality_points / total_credits

    return {
        "gpa": round(gpa, 2),
        "gpa_precise": round(gpa, 4),
        "scale": 4.0,
        "total_quality_points": round(total_quality_points, 4),
        "total_credits": round(total_credits, 4),
        "formula": "Sum(course grade points * course credits) / Total attempted credits",
        "courses": breakdown,
    }


# ==========================================
# 3. OpenAI Tool Schemas
# ==========================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_university_docs",
            "description": (
                "Search the uploaded Northstar University documents to find "
                "official facts about academic policies, attendance rules, "
                "course registration, course credits, prerequisites, study plans, "
                "GPA rules, FAQs, or advising office contact information. "
                "Do NOT call this for casual greetings or simple GPA arithmetic."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A clear search query describing the university "
                            "information needed, e.g., 'prerequisites for Machine Learning'."
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "description": (
                            "Number of most relevant chunks to retrieve (1 to 5). Default is 3."
                        ),
                        "minimum": 1,
                        "maximum": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_gpa",
            "description": (
                "Calculate a student's GPA on a 4.0 scale from a list of courses "
                "with numeric grade points (0.0 to 4.0) and credit hours (> 0). "
                "Use this whenever the student provides course grade points and "
                "credits and asks to calculate their GPA."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "courses": {
                        "type": "array",
                        "description": "List of courses included in the GPA calculation.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "course_name": {
                                    "type": "string",
                                    "description": "Optional course name or code (e.g., CS101).",
                                },
                                "grade_points": {
                                    "type": "number",
                                    "description": "Grade points earned on a 4.0 scale (0.0 to 4.0).",
                                },
                                "credits": {
                                    "type": "number",
                                    "description": "Credit hours for the course (must be > 0).",
                                },
                            },
                            "required": ["grade_points", "credits"],
                        },
                    }
                },
                "required": ["courses"],
            },
        },
    },
]


# ==========================================
# 4. Safe Tool Dispatcher
# ==========================================

def execute_tool(function_name: str, raw_arguments: str) -> dict[str, Any]:
    """
    Parse JSON arguments from the model and safely execute the requested tool.
    Returns any error as a dictionary so the LLM can handle it gracefully.
    """
    try:
        arguments = json.loads(raw_arguments) if raw_arguments else {}

        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object.")

        if function_name == "search_university_docs":
            return search_university_docs(**arguments)

        if function_name == "calculate_gpa":
            return calculate_gpa(**arguments)

        raise ValueError(f"Unknown tool: {function_name}")

    except Exception as error:
        return {
            "error": str(error),
            "error_type": type(error).__name__,
        }


# Quick standalone test
if __name__ == "__main__":
    print("=== Test 1: calculate_gpa ===")
    gpa_result = calculate_gpa([
        {"course_name": "Course 1", "grade_points": 3.7, "credits": 3},
        {"course_name": "Course 2", "grade_points": 3.0, "credits": 3},
    ])
    print(json.dumps(gpa_result, indent=2))

    print("\n=== Test 2: search_university_docs ===")
    rag_result = search_university_docs("What is the minimum attendance requirement?")
    print(json.dumps(rag_result, indent=2, ensure_ascii=False))