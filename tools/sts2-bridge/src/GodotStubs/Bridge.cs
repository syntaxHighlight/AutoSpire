namespace Godot.Bridge;

public struct PropertyInfo
{
    public Variant.Type Type;
    public StringName Name;
    public PropertyHint Hint;
    public string HintString;
    public PropertyUsageFlags Usage;
    public bool Exported;

    public PropertyInfo(Variant.Type type, StringName name, PropertyHint hint = PropertyHint.None,
        string hintString = "", PropertyUsageFlags usage = PropertyUsageFlags.Default, bool exported = false)
    {
        Type = type; Name = name; Hint = hint; HintString = hintString; Usage = usage; Exported = exported;
    }
}

public struct MethodInfo
{
    public StringName Name;
    public PropertyInfo ReturnVal;
    public MethodFlags Flags;
    public List<PropertyInfo>? DefaultArguments;
    public List<PropertyInfo>? Arguments;

    public MethodInfo(StringName name, PropertyInfo returnVal, MethodFlags flags,
        List<PropertyInfo>? arguments, List<PropertyInfo>? defaultArguments)
    {
        Name = name; ReturnVal = returnVal; Flags = flags;
        Arguments = arguments; DefaultArguments = defaultArguments;
    }
}

public static class ScriptManagerBridge
{
    public static void FrameworkGetGodotMethodList(IntPtr handle) { }
}

public static class CSharpInstanceBridge { }
