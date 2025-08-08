from typing import Dict, Any
import os
import datetime
from src.llm.llm_factory import LLMFactory
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, HumanMessagePromptTemplate
from langchain_core.runnables.history import RunnableWithMessageHistory
from pydantic import BaseModel, Field


class ChatbotService:
    def __init__(self):
        self.llm = LLMFactory().create_chat_model(os.getenv('MODEL_PROVIDER', 'openai'))
        qdrant_url = os.getenv('QDRANT_URL')
        qdrant_key = os.getenv('QDRANT_KEY')
        collection_name = os.getenv('QDRANT_COLLECTION_NAME')
        
        self.qdrant_store = QdrantVectorStore(
            url=qdrant_url,
            api_key=qdrant_key,
            collection_name=collection_name
        )

        # Crear el retriever
        retriever = self.qdrant_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )

        # Template del prompt
        template = """Responde la pregunta basándote únicamente en el siguiente contexto:
        Contexto:
        {context}

        Pregunta: {question}
        Respuesta:"""

        prompt = ChatPromptTemplate.from_template(template)

        # Crear la cadena usando LCEL
        self.chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

    async def process_question(self, question: str, user: str) -> Dict[str, Any]:
        """Procesa una pregunta del usuario y mantiene el historial de conversación"""
        try:
            response = await self.chain.ainvoke(question)
            
            return {
                "user": user,
                "question": question,
                "response": response,
                "timestamp": datetime.datetime.now().isoformat(),
                "status": "success"
            }
            
        except Exception as e:
            return {
                "user": user,
                "question": question,
                "response": f"Error al procesar la pregunta: {str(e)}",
                "timestamp": datetime.datetime.now().isoformat(),
                "status": "error"
            }
