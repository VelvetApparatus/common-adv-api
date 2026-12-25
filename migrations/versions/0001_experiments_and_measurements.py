"""experiments and measurements

Revision ID: 0001
Revises:
Create Date: 2026-12-25 18:43:13.218141

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("experiment_path", sa.String(), nullable=False),
        sa.Column("method", sa.String(), nullable=False),
        sa.Column("surrogate", sa.String(), nullable=False),
        sa.Column("dataset_version", sa.String(), nullable=False),
        sa.Column("status", sa.String(), nullable=False),
        sa.Column("training_examples", sa.Integer(), nullable=False),
        sa.Column("test_examples", sa.Integer(), nullable=False),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("parameters", sa.JSON(), nullable=False),
        sa.Column("delta_l2", sa.Double(), nullable=False),
        sa.Column("delta_linf", sa.Double(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("experiment_path"),
        sa.UniqueConstraint("name"),
    )
    op.create_table(
        "measurements",
        sa.Column("experiment_id", sa.Integer(), nullable=False),
        sa.Column("model", sa.String(), nullable=False),
        sa.Column("clean_accuracy", sa.Double(), nullable=False),
        sa.Column("adversarial_accuracy", sa.Double(), nullable=False),
        sa.Column("eligible_examples", sa.Integer(), nullable=False),
        sa.Column("successful_examples", sa.Integer(), nullable=False),
        sa.Column("fooling_rate", sa.Double(), nullable=True),
        sa.Column("targeted_asr", sa.Double(), nullable=True),
        sa.ForeignKeyConstraint(
            ["experiment_id"],
            ["experiments.id"],
        ),
        sa.PrimaryKeyConstraint("experiment_id", "model"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("measurements")
    op.drop_table("experiments")
