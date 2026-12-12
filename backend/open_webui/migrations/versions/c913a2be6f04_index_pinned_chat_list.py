"""Index active pinned chats in list order."""

import sqlalchemy as sa
from alembic import op

revision = 'c913a2be6f04'
down_revision = 'ba135f202611'
branch_labels = None
depends_on = None

INDEX_NAME = 'user_id_pinned_archived_updated_at_idx'


def upgrade() -> None:
    op.create_index(
        INDEX_NAME, 'chat', ['user_id', 'pinned', 'archived', sa.text('updated_at DESC')], if_not_exists=True
    )


def downgrade() -> None:
    op.drop_index(INDEX_NAME, table_name='chat', if_exists=True)
