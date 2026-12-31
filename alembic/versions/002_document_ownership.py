"""002_document_ownership

Existing documents have no recorded uploader. They are assigned to the oldest
admin account; without an admin they stay NULL, which no user can read.

Revision ID: 002_document_ownership
Revises: 001_initial_schema
"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = "002_document_ownership"
down_revision: Union[str, None] = "001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("documents") as batch:
        batch.add_column(sa.Column("owner_id", sa.Integer(), nullable=True))
        batch.create_foreign_key("fk_documents_owner_id", "users", ["owner_id"], ["id"], ondelete="SET NULL")
        batch.create_index("ix_documents_owner_id", ["owner_id"])
    op.execute("UPDATE documents SET owner_id = (SELECT MIN(id) FROM users WHERE role = 'admin')")


def downgrade() -> None:
    with op.batch_alter_table("documents") as batch:
        batch.drop_index("ix_documents_owner_id")
        batch.drop_constraint("fk_documents_owner_id", type_="foreignkey")
        batch.drop_column("owner_id")
