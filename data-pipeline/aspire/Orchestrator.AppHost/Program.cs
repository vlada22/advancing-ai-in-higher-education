var builder = DistributedApplication.CreateBuilder(args);

var qdrant = builder.AddContainer("qdrant", "qdrant/qdrant")
    .WithEndpoint(port: 6333, targetPort: 6333, name: "qdrant");

var mq = builder.AddContainer("rabbitmq", "rabbitmq", "3-management")
    .WithEndpoint(port: 5672, targetPort: 5672, name: "rabbitmq")
    .WithEndpoint(port: 15672, targetPort: 15672, name: "rabbitmq-management");

var filesService = builder.AddPythonProject("files-service", "../../files-service", "run.py",
    builder.Configuration["files-service-env"] ?? throw new NullReferenceException("files-service-env is missing"))
    .WithEndpoint(targetPort: 8111, scheme: "http", env: "FASTAPI_PORT");

var ingestionService = builder.AddPythonProject("ingestion-service", "../../ingestion-service", "run.py",
    builder.Configuration["ingestion-service-env"] ?? throw new NullReferenceException("ingestion-service-env is missing"))
    .WithEnvironment("qdrant_use_local", builder.Configuration["qdrant_use_local"])
    .WithEnvironment("qdrant_cloud_url", builder.Configuration["qdrant_cloud_url"])
    .WithEnvironment("qdrant_api_key", builder.Configuration["qdrant_api_key"]);
    
builder.Build().Run();