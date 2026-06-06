import os
import gradio as gr
from huggingface_hub import InferenceClient

# Load Hugging Face Token from Secrets
HF_TOKEN = os.getenv("HF_TOKEN")

client = InferenceClient(
    token=HF_TOKEN
)

MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def generate_email(
    applicant_name,
    recruiter_name,
    company_name,
    job_role,
    skills,
    experience,
    purpose,
    tone
):

    prompt = f"""
You are an expert recruiter outreach assistant.

Write a professional cold email FROM a job applicant TO a recruiter.

IMPORTANT RULES:
- The sender is the applicant.
- The recipient is the recruiter.
- Never say the applicant is a recruiter.
- Never write phrases such as:
  "I am reaching out to you as a recruiter"
  or
  "I am a recruiter."
- The email should be written from the applicant's perspective.

Applicant Name:
{applicant_name}

Recruiter Name:
{recruiter_name}

Company:
{company_name}

Target Role:
{job_role}

Applicant Skills:
{skills}

Projects and Experience:
{experience}

Purpose:
{purpose}

Tone:
{tone}

Generate:
1. A strong subject line
2. Personalized email body
3. Professional closing

Keep the email under 250 words.
"""

    try:

        completion = client.chat_completion(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert career coach who writes recruiter outreach emails for job applicants."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=500
        )

        return completion.choices[0].message.content

    except Exception as e:
        return f"Error:\n\n{str(e)}"


demo = gr.Interface(
    fn=generate_email,

    inputs=[
        gr.Textbox(
            label="Your Name",
            placeholder="Antara Sarkar"
        ),

        gr.Textbox(
            label="Recruiter's Name",
            placeholder="Sarah Johnson"
        ),

        gr.Textbox(
            label="Company Name",
            placeholder="IBM"
        ),

        gr.Textbox(
            label="Target Job Role",
            placeholder="Data Engineer"
        ),

        gr.Textbox(
            label="Skills",
            lines=3,
            placeholder="Python, SQL, Machine Learning, Data Analytics, Deep Learning"
        ),

        gr.Textbox(
            label="Projects / Experience",
            lines=5,
            placeholder="AI Job Application Cold Email Generator, AI CCTV Surveillance System, Data Analytics Projects..."
        ),

        gr.Textbox(
            label="Purpose",
            placeholder="Seeking entry-level opportunities and requesting an interview."
        ),

        gr.Dropdown(
            choices=[
                "Professional",
                "Friendly",
                "Confident"
            ],
            value="Professional",
            label="Tone"
        )
    ],

    outputs=gr.Textbox(
        label="Generated Cold Email",
        lines=20
    ),

    title="📧 AI Job Application Cold Email Generator",

    description="""
Generate personalized recruiter outreach emails using AI.
Ideal for students, fresh graduates, and professionals seeking job opportunities.
"""
)

port = int(os.environ.get("PORT", 7860))

demo.launch(
    server_name="0.0.0.0",
    server_port=port
)
