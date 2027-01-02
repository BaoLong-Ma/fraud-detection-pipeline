import os
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from sqlalchemy import Column, DateTime, Float, Boolean, String, JSON, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

DATABASE_URL = os.getenv(
    "DATABASE_URL", 
    "postgresql://mlops:mlops_password@localhost:5432/postgres"
)

engine = create_engine(DATABASE_URL)
session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionLog(Base) :
    __tablename__ = "prediction_log"

    transaction_id = Column(String, primary_key=True)
    features = Column(JSON, nullable=False)
    fraud_proba = Column(Float, nullable=False)
    is_fraud = Column(Boolean, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False)


def init_db() : 
    Base.metadata.create_all(bind=engine)

def log_prediction(features : dict, fraud_proba : float, is_fraud : bool) :
    t_id = str(uuid.uuid4())

    entry = PredictionLog(
        transaction_id=t_id,
        features=features,
        fraud_proba=fraud_proba,
        is_fraud=is_fraud,
        timestamp=datetime.now(timezone.utc),
    )
    
    with session() as s : 
        s.add(entry)
        s.commit()
