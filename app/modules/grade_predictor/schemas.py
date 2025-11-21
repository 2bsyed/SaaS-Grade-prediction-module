from pydantic import BaseModel, Field
from typing import List, Optional

class StudentProfileInput(BaseModel):
    # Demographics
    gender: str = Field(..., description="Gender of the student", examples=["Male", "Female"])
    age: int = Field(..., ge=15, le=100, description="Age of the student")
    monthly_family_income: float = Field(..., ge=0, description="Monthly family income")
    living_with: str = Field(..., description="Who the student lives with", examples=["Family", "Bachelor"])
    relationship_status: str = Field(..., description="Relationship status", examples=["Single", "In a relationship"])

    # Academic Info
    program: str = Field(..., description="Enrolled program", examples=["BCSE"])
    current_semester: int = Field(..., ge=1, le=12, description="Current semester")
    hsc_passing_year: int = Field(..., ge=2000, le=2030, description="HSC passing year")
    admission_year: int = Field(..., ge=2000, le=2030, description="University admission year")
    credits_completed: int = Field(..., ge=0, description="Total credits completed")
    current_cgpa: float = Field(..., ge=0.0, le=4.0, description="Current CGPA")
    
    # Habits & Behavior
    study_hours_daily: float = Field(..., ge=0, le=24, description="Daily study hours")
    study_sessions_daily: int = Field(..., ge=0, description="Number of study sessions per day")
    social_media_hours_daily: float = Field(..., ge=0, le=24, description="Daily hours spent on social media")
    skill_development_hours_daily: float = Field(..., ge=0, le=24, description="Daily hours spent on skill development")
    average_attendance: str = Field(..., description="Average attendance (e.g., '90-95' or '95')")
    
    # Preferences & Status
    learning_mode: str = Field(..., description="Preferable learning mode", examples=["Offline", "Online"])
    english_proficiency: str = Field(..., description="English proficiency status", examples=["Intermediate", "Basic"])
    interested_area: str = Field(..., description="Area of interest")
    skills: str = Field(..., description="Skills possessed")
    
    # Boolean/Categorical Questions (Yes/No)
    has_scholarship: str = Field(..., pattern="^(Yes|No)$")
    uses_transportation: str = Field(..., pattern="^(Yes|No)$")
    uses_smartphone: str = Field(..., pattern="^(Yes|No)$")
    has_pc: str = Field(..., pattern="^(Yes|No)$")
    fallen_in_probation: str = Field(..., pattern="^(Yes|No)$")
    got_suspension: str = Field(..., pattern="^(Yes|No)$")
    attends_consultancy: str = Field(..., pattern="^(Yes|No)$")
    engaged_co_curricular: str = Field(..., pattern="^(Yes|No)$")
    has_health_issues: str = Field(..., pattern="^(Yes|No)$")
    has_physical_disabilities: str = Field(..., pattern="^(Yes|No)$")

class PredictionResponse(BaseModel):
    predicted_sgpa: float
    risk_level: str
    contributing_factors: List[str]
