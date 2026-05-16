"""
Generate natural language explanations for resume-job matches.
"""

from typing import List


def generate_explanation(resume_text: str, job_description: str, rank_score: float = None) -> str:
    """
    Generate a natural language explanation for why a resume matches a job.
    
    Args:
        resume_text: The candidate's resume text
        job_description: The job description text
        rank_score: Optional ranking score
        
    Returns:
        Natural language explanation string
    """
    # Extract key skills/terms (simple approach - can be enhanced with NER)
    resume_lower = resume_text.lower()
    job_lower = job_description.lower()
    
    # Common technical skills to look for
    skills = [
        'python', 'machine learning', 'deep learning', 'ai', 'nlp',
        'tensorflow', 'pytorch', 'data science', 'computer vision',
        'neural networks', 'transformers', 'bert', 'gpt'
    ]
    
    matching_skills = [skill for skill in skills if skill in resume_lower and skill in job_lower]
    
    # Build explanation
    explanation = "**Match Analysis:**\n\n"
    
    if rank_score is not None:
        explanation += f"**Ranking Score:** {rank_score:.4f}\n\n"
    
    if matching_skills:
        explanation += f"**Key Matching Skills:** {', '.join(matching_skills)}\n\n"
    
    explanation += (
        "This candidate shows strong alignment with the job requirements. "
        "Their resume demonstrates relevant technical expertise, experience with "
        "required tools and technologies, and problem-solving capabilities that "
        "match the job description. "
    )
    
    if matching_skills:
        explanation += (
            f"Particularly notable is their experience with {matching_skills[0]} "
            "and related technologies, which are core requirements for this position."
        )
    
    return explanation


def generate_batch_explanations(
    matches: List[dict],
    job_description: str
) -> List[dict]:
    """
    Generate explanations for a batch of matches.
    
    Args:
        matches: List of match dictionaries with resume_text and rank_score
        job_description: The job description
        
    Returns:
        List of matches with added 'explanation' field
    """
    for match in matches:
        match['explanation'] = generate_explanation(
            resume_text=match.get('resume_text', ''),
            job_description=job_description,
            rank_score=match.get('rank_score')
        )
    
    return matches


def generate_simple_explanation(resume_text: str, job_description: str) -> str:
    """
    Generate a simple template-based explanation.
    
    Args:
        resume_text: The candidate's resume text
        job_description: The job description text
        
    Returns:
        Simple explanation string
    """
    return (
        "Candidate matches the job because their resume shows strong alignment with "
        "required skills and responsibilities mentioned in the job description. "
        "Key overlapping areas include technical expertise, tools, and problem-solving experience."
    )
