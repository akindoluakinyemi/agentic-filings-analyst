output "api_url" {
  value = aws_lambda_function_url.api.function_url
}

output "api_key" {
  value     = random_password.api_key.result
  sensitive = true
}

output "database_url" {
  value     = local.database_url
  sensitive = true
}

output "pdf_bucket" {
  value = aws_s3_bucket.pdfs.bucket
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "function_name" {
  value = aws_lambda_function.api.function_name
}
