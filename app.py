import os
import gradio as gr
from huggingface_hub import InferenceClient

# Hugging Face Token from Space Secrets
HF_TOKEN = os.getenv("HF_TOKEN")

client = InferenceClient(
    token=HF_TOKEN
)

MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def generate_email(
    recruiter_name,
    company_name,
    job_role,
    skills,
    experience,
    purpose,
    tone
):
    prompt = f"""
Write a professional cold email from a job applicant to a recruiter.

Recruiter Name: {recruiter_name}
Company Name: {company_name}
Target Job Role: {job_role}

Applicant Skills:
{skills}

Projects and Experience:
{experience}

Purpose:
{purpose}

Tone:
{tone}

Requirements:
- Generate an engaging subject line.
- Introduce the applicant professionally.
- Highlight relevant skills and projects.
- Explain why the applicant is interested in the role.
- Request an opportunity to connect or interview.
- Keep the email under 250 words.
- Maintain a professional tone.
"""

    try:
        completion = client.chat_completion(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert career coach and recruiter outreach specialist."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=500,
        )

        return completion.choices[0].message.content

    except Exception as e:
        return f"Error:\n\n{str(e)}"


demo = gr.Interface(
    fn=generate_email,
    inputs=[
        gr.Textbox(
            label="Recruiter Name",
            placeholder="e.g., Sarah Johnson"
        ),
        gr.Textbox(
            label="Company Name",
            placeholder="e.g., IBM"
        ),
        gr.Textbox(
            label="Target Job Role",
            placeholder="e.g., Data Engineer"
        ),
        gr.Textbox(
            label="Skills",
            placeholder="Python, SQL, Machine Learning, Data Analytics"
        ),
        gr.Textbox(
            label="Projects / Experience",
            lines=4,
            placeholder="AI Cold Email Generator, AI CCTV Surveillance System, Internship Experience..."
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
Generate personalized cold emails for recruiters using AI.
Perfect for job seekers, fresh graduates, and career switchers.
"""
)

demo.launch(
    server_name="0.0.0.0",
    server_port=7860
)
