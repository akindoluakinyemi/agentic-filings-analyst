resource "random_password" "db" {
  length  = 32
  special = false # keeps the connection URL free of characters that need escaping
}

resource "aws_db_subnet_group" "main" {
  name       = var.project
  subnet_ids = aws_subnet.main[*].id
}

# PostgreSQL 16 with pgvector (CREATE EXTENSION vector works on RDS out of the box).
resource "aws_db_instance" "main" {
  identifier              = var.project
  engine                  = "postgres"
  engine_version          = "16"
  instance_class          = var.db_instance_class
  allocated_storage       = 20
  storage_type            = "gp3"
  storage_encrypted       = true
  db_name                 = "filings"
  username                = "filings"
  password                = random_password.db.result
  db_subnet_group_name    = aws_db_subnet_group.main.name
  vpc_security_group_ids  = [aws_security_group.db.id]
  publicly_accessible     = true
  backup_retention_period = 1
  skip_final_snapshot     = true # a demo database; the PDFs and code can rebuild it
  deletion_protection     = false
  apply_immediately       = true
  depends_on              = [aws_route_table_association.main]
}

locals {
  database_url = "postgresql://filings:${random_password.db.result}@${aws_db_instance.main.address}:5432/filings?sslmode=require"
}
