import os
import gradio as gr
from huggingface_hub import InferenceClient

HF_TOKEN = os.getenv("HF_TOKEN")

client = InferenceClient(token=HF_TOKEN)

MODEL = "meta-llama/Llama-3.1-8B-Instruct"


# ---------------------------
# EMAIL GENERATOR
# ---------------------------
def generate_email(
    applicant_name,
    recruiter_name,
    company_name,
    job_role,
    skills,
    experience,
    tone
):

    prompt = f"""
You are an expert recruiter outreach assistant.

Write a SHORT, HIGH-CONFIDENCE cold email from a JOB APPLICANT to a RECRUITER.

STRICT RULES:
- Email must be 180–200 words max
- No fluff or long introductions
- Be direct, confident, and professional
- Applicant is asking for opportunity or referral
- Never say applicant is a recruiter

DETAILS:

Applicant Name: {applicant_name}
Recruiter Name: {recruiter_name}
Company: {company_name}
Target Role: {job_role}

Skills:
{skills}

Experience:
{experience}

Tone:
{tone}

FORMAT:
1. Subject line (1 line)
2. Email body (2 short paragraphs max)
3. Simple closing line
"""

    try:
        completion = client.chat_completion(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You write crisp, high-impact cold emails for job seekers."
                },
                {"role": "user", "content": prompt}
            ],
            max_tokens=300
        )

        return completion.choices[0].message.content

    except Exception as e:
        return f"Error: {str(e)}"


# ---------------------------
# LINKEDIN MESSAGE GENERATOR
# ---------------------------
def generate_linkedin_message(
    applicant_name,
    recruiter_name,
    company_name,
    job_role,
    skills,
    experience,
    tone
):

    prompt = f"""
You are an expert LinkedIn outreach assistant.

Write a SHORT LinkedIn connection message from a JOB APPLICANT to a RECRUITER.

STRICT RULES:
- 100–150 words max
- Friendly, natural tone
- No email formatting
- Must sound conversational
- End with a soft CTA (connect / chat)

DETAILS:

Applicant Name: {applicant_name}
Recruiter Name: {recruiter_name}
Company: {company_name}
Target Role: {job_role}

Skills:
{skills}

Experience:
{experience}

Tone:
{tone}
"""

    try:
        completion = client.chat_completion(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You write concise, high-conversion LinkedIn outreach messages."
                },
                {"role": "user", "content": prompt}
            ],
            max_tokens=200
        )

        return completion.choices[0].message.content

    except Exception as e:
        return f"Error: {str(e)}"


# ---------------------------
# GRADIO UI (FIXED - NO DUPLICATION)
# ---------------------------
with gr.Blocks() as demo:

    gr.Markdown("# 📧 AI Outreach Generator (Email + LinkedIn)")

    with gr.Tab("Cold Email Generator"):

        email_name = gr.Textbox(label="Your Name")
        email_recruiter = gr.Textbox(label="Recruiter's Name")
        email_company = gr.Textbox(label="Company Name")
        email_role = gr.Textbox(label="Target Job Role")
        email_skills = gr.Textbox(label="Skills (comma separated)")
        email_exp = gr.Textbox(label="Experience / Projects", lines=3)
        email_tone = gr.Dropdown(
            ["Professional", "Confident", "Very Direct"],
            value="Confident",
            label="Tone"
        )

        email_btn = gr.Button("Generate Cold Email")
        email_output = gr.Textbox(label="Generated Email", lines=12)

        email_btn.click(
            fn=generate_email,
            inputs=[
                email_name,
                email_recruiter,
                email_company,
                email_role,
                email_skills,
                email_exp,
                email_tone
            ],
            outputs=email_output
        )

    with gr.Tab("LinkedIn Message Generator"):

        li_name = gr.Textbox(label="Your Name")
        li_recruiter = gr.Textbox(label="Recruiter's Name")
        li_company = gr.Textbox(label="Company Name")
        li_role = gr.Textbox(label="Target Job Role")
        li_skills = gr.Textbox(label="Skills (comma separated)")
        li_exp = gr.Textbox(label="Experience / Projects", lines=3)
        li_tone = gr.Dropdown(
            ["Professional", "Confident", "Very Direct"],
            value="Confident",
            label="Tone"
        )

        li_btn = gr.Button("Generate LinkedIn Message")
        li_output = gr.Textbox(label="Generated LinkedIn Message", lines=10)

        li_btn.click(
            fn=generate_linkedin_message,
            inputs=[
                li_name,
                li_recruiter,
                li_company,
                li_role,
                li_skills,
                li_exp,
                li_tone
            ],
            outputs=li_output
        )


# ---------------------------
# LAUNCH
# ---------------------------
port = int(os.environ.get("PORT", 7860))

demo.launch(
    server_name="0.0.0.0",
    server_port=port
)
