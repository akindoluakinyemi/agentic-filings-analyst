variable "region" {
  type    = string
  default = "eu-west-1"
}

variable "project" {
  type    = string
  default = "filings-agent"
}

variable "my_ip_cidr" {
  type        = string
  description = "Your public IP as a /32 (e.g. 86.40.1.2/32): the only address allowed to reach the database directly, for loading data. `make my-ip` prints it."
}

variable "llm_model" {
  type        = string
  default     = "eu.anthropic.claude-sonnet-4-6"
  description = "Bedrock inference profile id for the agent."
}

variable "image_tag" {
  type    = string
  default = "latest"
}

variable "db_instance_class" {
  type    = string
  default = "db.t4g.micro"
}

variable "max_queries_per_day" {
  type    = number
  default = 100
}

variable "alert_email" {
  type        = string
  default     = ""
  description = "If set: monthly budget alert and Lambda error alarm are emailed here."
}

variable "monthly_budget_usd" {
  type    = number
  default = 25
}
