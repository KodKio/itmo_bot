import json
from langchain import hub
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_community.tools.google_serper.tool import GoogleSerperResults
from langchain.agents import create_structured_chat_agent, AgentExecutor
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate

import os
from getpass import getpass

os.environ["SERPER_API_KEY"] = 'SERPER_API_KEY'

with open('./data/plan.json', 'r', encoding='utf-8') as f:
    curriculum_data = json.load(f)

llm = ChatOpenAI(
    base_url='http://localhost:1234/v1',
    api_key='not-needed',
    model="qwen/qwen3-14b",
    temperature=0
)

search_wrapper = GoogleSerperAPIWrapper(gl='ru', hl='ru', k=10)
search = GoogleSerperResults(api_wrapper=search_wrapper)
tools = [search]

prompt_template = hub.pull('kodkio/itmo-exam-bot') # https://smith.langchain.com/prompts/itmo-exam-bot/playground?organizationId=e3c0d2fa-58aa-4c0d-96b8-3fda8716075a

agent = create_structured_chat_agent(llm, tools, prompt_template)
agent_executor = AgentExecutor(agent=agent, tools=tools, handle_parsing_errors=True, verbose=True)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text('Привет! Я бот для помощи с учебными планами. Задайте свой вопрос.')

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_message = update.message.text
    response = process_user_input(user_message)
    await update.message.reply_text(response)

def process_user_input(user_message: str) -> str:
    curriculum_info = json.dumps(curriculum_data, ensure_ascii=False, indent=2)
    # prompt = prompt_template.format(question=user_message, curriculum_data=curriculum_info)

    response = agent_executor.invoke({"question": user_message, 'curriculum_data': curriculum_info})
    return response.get('output', 'Извините, я не смог обработать ваш запрос.')


def main() -> None:
    application = ApplicationBuilder().token("TELEGRAM_BOT_TOKEN").build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    application.run_polling()

if __name__ == '__main__':
    main()