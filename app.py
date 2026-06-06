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
- Email must be 100–150 words max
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
2. Email body (short, confident, 2–3 paragraphs max)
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
        return f"Error:\n{str(e)}"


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
- Max 60–100 words
- No long paragraphs
- Friendly but professional tone
- Must sound natural (not like an email)
- End with a simple call-to-action (connect or quick chat)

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
        return f"Error:\n{str(e)}"


# ---------------------------
# GRADIO UI (TABS)
# ---------------------------
with gr.Blocks() as demo:

    gr.Markdown("# 📧 AI Outreach Generator")

    with gr.Tab("Cold Email Generator"):
        email_ui = gr.Interface(
            fn=generate_email,
            inputs=[
                gr.Textbox(label="Your Name"),
                gr.Textbox(label="Recruiter's Name"),
                gr.Textbox(label="Company Name"),
                gr.Textbox(label="Target Job Role"),
                gr.Textbox(label="Skills (comma separated)"),
                gr.Textbox(label="Experience / Projects", lines=3),
                gr.Dropdown(
                    ["Professional", "Confident", "Very Direct"],
                    value="Confident",
                    label="Tone"
                )
            ],
            outputs=gr.Textbox(label="Generated Cold Email", lines=15)
        )
        email_ui.render()

    with gr.Tab("LinkedIn Message Generator"):
        linkedin_ui = gr.Interface(
            fn=generate_linkedin_message,
            inputs=[
                gr.Textbox(label="Your Name"),
                gr.Textbox(label="Recruiter's Name"),
                gr.Textbox(label="Company Name"),
                gr.Textbox(label="Target Job Role"),
                gr.Textbox(label="Skills (comma separated)"),
                gr.Textbox(label="Experience / Projects", lines=3),
                gr.Dropdown(
                    ["Professional", "Confident", "Very Direct"],
                    value="Confident",
                    label="Tone"
                )
            ],
            outputs=gr.Textbox(label="Generated LinkedIn Message", lines=10)
        )
        linkedin_ui.render()


port = int(os.environ.get("PORT", 7860))

demo.launch(
    server_name="0.0.0.0",
    server_port=port
)
