using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Security.Cryptography;
using HarmonyLib;

if (args.Length != 2) throw new ArgumentException("Expected CLI assembly and game lib directory");
var cli = Path.GetFullPath(args[0]);
var lib = Path.GetFullPath(args[1]);
var godot = Path.GetDirectoryName(cli)!;
AppContext.SetData("APP_CONTEXT_BASE_DIRECTORY", godot + Path.DirectorySeparatorChar);
var assembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(cli);
var dependencyPath = assembly.GetType("Sts2Headless.Runtime.GameLibrary", throwOnError: true)!
    .GetMethod("DependencyPath", BindingFlags.Static | BindingFlags.NonPublic)!
    .CreateDelegate<Func<string, string?, string?, string>>();
AssemblyLoadContext.Default.Resolving += (context, name) =>
{
    var path = dependencyPath(lib, name.Name, null);
    if (File.Exists(path)) return context.LoadFromAssemblyPath(path);
    path = Path.Combine(godot, name.Name + ".dll");
    return File.Exists(path) ? context.LoadFromAssemblyPath(path) : null;
};
Audit(assembly, dependencyPath(lib, "sts2", null), lib, godot);

[MethodImpl(MethodImplOptions.NoInlining)]
static void Audit(Assembly assembly, string gamePath, string lib, string godot)
{
    var bootstrap = assembly.GetType("Sts2Headless.RunSimulator", throwOnError: true)!
        .GetMethod("EnsureModelDbInitialized", BindingFlags.Static | BindingFlags.NonPublic)
        ?? throw new MissingMethodException("RunSimulator.EnsureModelDbInitialized");
    if (Harmony.GetAllPatchedMethods().Any()) throw new InvalidOperationException("Unexpected patches before bootstrap");
    var output = Console.Out;
    Console.SetOut(Console.Error);
    try { bootstrap.Invoke(null, null); }
    finally { Console.SetOut(output); }
    var game = AssemblyLoadContext.Default.Assemblies.Single(candidate => candidate.GetName().Name == "sts2");
    var testMode = game.GetType("MegaCrit.Sts2.Core.TestSupport.TestMode", throwOnError: true)!
        .GetProperty("IsOn", BindingFlags.Static | BindingFlags.Public)?.GetValue(null);
    if (testMode is not true) throw new InvalidOperationException("Bootstrap did not activate native TestMode");
    var modState = game.GetType("MegaCrit.Sts2.Core.Modding.ModManager", throwOnError: true)!
        .GetProperty("State", BindingFlags.Static | BindingFlags.Public)?.GetValue(null)?.ToString();
    if (modState != "Skipped") throw new InvalidOperationException($"Unexpected mod initialization state: {modState}");
    ExpectLoaded(game, gamePath);
    ExpectLoaded(typeof(Harmony).Assembly, Path.Combine(lib, "0Harmony.dll"));
    ExpectLoaded(AssemblyLoadContext.Default.Assemblies.Single(a => a.GetName().Name == "GodotSharp"),
        Path.Combine(godot, "GodotSharp.dll"));

    // Artifact hashes include the exact zero-run runtime DLLs read here.
    foreach (var path in new[] { assembly.Location, gamePath, Path.Combine(lib, "0Harmony.dll"), Path.Combine(godot, "GodotSharp.dll") })
    {
        using var stream = File.OpenRead(path);
        Console.Error.WriteLine($"audit_sha256 {Convert.ToHexStringLower(SHA256.HashData(stream))} {Path.GetFileName(path)}");
    }
    Console.Error.WriteLine($"audit_runtime {Environment.Version} {System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture} native_mods={modState}");

    var compiled = Harmony.GetAllPatchedMethods().ToArray();
    var rows = new List<string>();
    foreach (var original in compiled)
    {
        var info = Harmony.GetPatchInfo(original) ?? throw new InvalidOperationException($"Missing patch info for {original}");
        Write(info.Prefixes, "prefix", original);
        Write(info.Postfixes, "postfix", original);
        Write(info.Transpilers, "transpiler", original);
        Write(info.Finalizers, "finalizer", original);
    }
    Console.WriteLine("owner\tkind\tassembly\ttarget\tcallback");
    foreach (var row in rows.Order(StringComparer.Ordinal))
        Console.WriteLine(row);

    void Write(IEnumerable<Patch> patches, string kind, MethodBase original)
    {
        foreach (var patch in patches)
        {
            var member = patch.PatchMethod;
            rows.Add(string.Join('\t', patch.owner, kind, original.DeclaringType!.Assembly.GetName().Name,
                Signature(original), $"{TypeName(member.DeclaringType!)}.{member.Name}"));
        }
    }
}

static void ExpectLoaded(Assembly assembly, string path)
{
    if (assembly.Location != path) throw new InvalidOperationException($"Expected {path}, loaded {assembly.Location}");
}

static string Signature(MethodBase method)
    => $"{TypeName(method.DeclaringType!)}.{method.Name}({string.Join(", ", method.GetParameters().Select(p => TypeName(p.ParameterType)))})"
        + (method is MethodInfo info ? $" -> {TypeName(info.ReturnType)}" : "");

static string TypeName(Type type)
{
    if (type.IsArray) return $"{TypeName(type.GetElementType()!)}[{new string(',', type.GetArrayRank() - 1)}]";
    if (type.IsByRef) return $"{TypeName(type.GetElementType()!)}&";
    if (!type.IsGenericType) return type.FullName ?? type.Name;
    var name = type.GetGenericTypeDefinition().FullName!;
    return $"{name[..name.IndexOf('`')]}<{string.Join(", ", type.GetGenericArguments().Select(TypeName))}>";
}
