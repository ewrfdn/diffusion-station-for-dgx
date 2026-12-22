from peewee import DoubleField, IntegerField, TextField

from .base_model import BaseModel


class LoginLimit(BaseModel):
    account_id = TextField(primary_key=True)
    failures = IntegerField()
    locked_until = DoubleField()
    expires_at = DoubleField(index=True)

    class Meta:
        table_name = "login_limits"
